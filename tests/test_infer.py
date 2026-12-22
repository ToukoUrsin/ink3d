"""CPU tests of the inference tiling (ink3d/infer.py) and of the scoring code (bench/metrics.py, bench/score_zarr.py).
The predictor in these tests is a CPU STAND-IN (fake_predictor, patched in for infer.build_predictor): they test the
tiling, blending, output format and argument checks, not the networks (tests/test_rules.py has the GPU test with the
real predictor).

- the crop grid is global (anchored on the volume origin), and the default grid equals the previous block-relative one
  for 128-aligned blocks;
- --seamless (the default) output is bit-identical for different --block / --zroi / --bbox splits (end to end through infer.main);
- the single pass (--single-pass, the default with --seamless) is bit-identical to the block schedule (--no-single-pass,
  the reference) for several --worker/--workers splits (workers finishing in any order), --zroi splits, an unaligned
  --bbox, a RAM budget that forces spills and --near-points, computes every crop of the grid exactly once, and a
  single-pass worker killed with SIGKILL and restarted with --resume gives the same zarr;
- --near-points gives the same values as a full --seamless run near the points;
- the output is an OME-Zarr group (ink + coverage, multiscales with the voxel spacing); coverage marks the voxels a
  crop wrote a sheet value to;
- unaligned --zroi / --bbox / --block are refused without --allow-unaligned;
- the voxel spacing comes from the OME-Zarr metadata or the volume name, and a --spacing-um more than 1 % off is refused;
- bench0841's point blending weights equal infer.py's voxel window;
- --resume: a run killed with SIGKILL and restarted with --resume gives the same zarr as an uninterrupted run.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d import infer  # noqa: E402
from ink3d.volume import read_padded  # noqa: E402


class ArrVolume:
    def __init__(self, data):
        self.data = data; self.shape = data.shape

    def read(self, z0, y0, x0, dz, dy, dx, fill=0):
        return read_padded(self.data, (z0, y0, x0, z0 + dz, y0 + dy, x0 + dx), fill)


def layered(shape, seed=0):
    """Synthetic layered sheets with noise (uint8), enough structure for a crop-dependent fake predictor."""
    z, y, x = np.meshgrid(*(np.arange(s) for s in shape), indexing="ij")
    r = np.hypot(y - shape[1] * 0.3, x - shape[2] * 0.4) + 0.05 * z
    ct = 120 + 100 * np.sin(r / 3.0) + np.random.default_rng(seed).normal(0, 20, shape)
    ct[: shape[0] // 8] = 0                       # an empty slab: crops there are skipped (min_fill)
    return np.clip(ct, 0, 255).astype(np.uint8)


def fake_predictor(ct, umb):
    """Depends on the whole crop (mean) and on the umbilicus, so blending order and crop choice matter."""
    m = ct.mean() / 255
    ink = torch.sigmoid((ct / 255 - 0.5) * 4 + m + 0.01 * umb.sum() / ct.shape[0])
    return {"ink": ink, "weight": (ct > 60).float()}


UMB = np.array([[0.0, 30.0, 40.0], [500.0, 34.0, 38.0]])


def blend(vol, region, crop, step, blocks_along, seamless, allowed=None):
    """Run run_block over a partition of region (z0, y0, x0, z1, y1, x1) given as cut points per axis."""
    z0, y0, x0, z1, y1, x1 = region
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
    cuts = [sorted({lo, hi, *[c for c in cs if lo < c < hi]}) for (lo, hi), cs in zip(((z0, z1), (y0, y1), (x0, x1)), blocks_along)]
    for a0, a1 in zip(cuts[0], cuts[0][1:]):
        for b0, b1 in zip(cuts[1], cuts[1][1:]):
            for c0, c1 in zip(cuts[2], cuts[2][1:]):
                arr, _ = infer.run_block(fake_predictor, vol, (a0, b0, c0, a1, b1, c1), crop, step, UMB, torch.device("cpu"),
                                         seamless=seamless, allowed=allowed)
                out[a0 - z0:a1 - z0, b0 - y0:b1 - y0, c0 - x0:c1 - x0] = arr
    return out


def test_crop_grid_is_global_and_default_matches_previous():
    crop, step = 256, 128
    for z0 in (0, 128, 768, 12288):
        for z1 in (z0 + 768, z0 + 500, z0 + 129):
            half = (crop - step) // 2
            old = list(range(z0 - half, z1 - crop + half + step, step))      # previous block-relative grid
            assert infer.crop_starts(z0, z1, crop, step, False) == old
    for lo, hi in ((0, 768), (100, 333), (12000, 12512)):
        s = infer.crop_starts(lo, hi, crop, step, True)
        assert all((v + 64) % 128 == 0 for v in s), "crop starts on the global grid off + k*step"
        assert s[0] < lo < s[0] + crop and s[0] - step + crop <= lo, "first crop is the first one that intersects"
        assert s[-1] < hi <= s[-1] + step
    assert len(infer.crop_starts(0, 768, crop, step, True)) == 8 and len(infer.crop_starts(0, 768, crop, step, False)) == 6


def test_seamless_is_partition_invariant_and_default_is_not():
    vol = ArrVolume(layered((80, 72, 72)))
    crop, step = 32, 16
    region = (0, 0, 0, 80, 72, 72)
    parts = [([], [], []), ([40], [32], [24, 48]), ([17, 50], [], [36])]
    seam = [blend(vol, region, crop, step, p, True) for p in parts]
    for o in seam[1:]:
        np.testing.assert_array_equal(seam[0], o)
    assert seam[0].any()
    dflt = [blend(vol, region, crop, step, p, False) for p in parts]
    assert not np.array_equal(dflt[0], dflt[1]), "the default grid depends on block faces (why --seamless exists)"
    # away from any block face the default equals seamless
    np.testing.assert_array_equal(dflt[0][16:64, 16:56, 16:56], seam[0][16:64, 16:56, 16:56])


def test_near_points_matches_full_seamless_near_points():
    vol = ArrVolume(layered((80, 72, 72), seed=3))
    crop, step, r = 32, 16, 3.0
    pts = np.array([[40.2, 30.7, 20.1], [55.5, 60.2, 50.9], [70.0, 10.0, 66.0]])
    allowed = infer.crops_near_points(pts, crop, step, r)
    full = blend(vol, (0, 0, 0, 80, 72, 72), crop, step, ([40], [], [36]), True)
    near = blend(vol, (0, 0, 0, 80, 72, 72), crop, step, ([], [32], []), True, allowed=allowed)
    for p in pts:
        lo = np.floor(p - r).astype(int); hi = np.ceil(p + r).astype(int) + 1
        sl = tuple(slice(max(a, 0), b) for a, b in zip(lo, hi))
        np.testing.assert_array_equal(full[sl], near[sl])
    assert len(allowed) < len(infer.crop_starts(0, 80, crop, step, True)) * 5 * 5


def test_infer_main_seamless_independent_of_block_zroi_bbox(tmp_path, monkeypatch):
    zarr = pytest.importorskip("zarr")
    data = layered((96, 64, 64), seed=5)
    src = tmp_path / "vol.zarr"
    a = zarr.open_array(str(src / "0"), mode="w", shape=data.shape, chunks=(32, 32, 32), dtype="uint8")
    a[:] = data
    (tmp_path / "u.json").write_text(json.dumps({"points": UMB.tolist()}))
    monkeypatch.setattr(infer, "build_predictor", lambda a, device: fake_predictor)
    base = ["--volume", str(src), "--spacing-um", "9.0", "--crop", "32", "--step", "16", "--umbilicus", str(tmp_path / "u.json"),
            "--device", "cpu", "--seamless", "--no-single-pass"]      # the block schedule (the reference of the single pass)
    # tiny blocks / unaligned bounds on purpose (one process at a time): --allow-unaligned
    runs = {"whole": [["--block", "128"]],
            "blocks32": [["--block", "32", "--allow-unaligned"]],
            "zroi": [["--zroi", "0", "50", "--allow-unaligned"], ["--zroi", "50", "96", "--allow-unaligned"]],
            "bbox_workers": [["--bbox", "0", "0", "0", "96", "64", "64", "--block", "32", "--allow-unaligned", "--worker", str(w),
                              "--workers", "3"] for w in range(3)]}
    outs = {}
    for name, calls in runs.items():
        o = tmp_path / f"{name}.zarr"
        for extra in calls:
            infer.main(base + extra + ["--out", str(o)])
        outs[name] = infer.open_output(o)[0][:]
    assert outs["whole"].any()
    for name, v in outs.items():
        np.testing.assert_array_equal(outs["whole"], v, err_msg=name)
    # --near-points: same values as the full run within --near-radius of the points
    pts = np.array([[30.3, 20.6, 40.2], [70.0, 50.5, 12.4]])
    np.savez(tmp_path / "pts.npz", zyx=pts)
    infer.main(base + ["--block", "32", "--allow-unaligned", "--near-points", str(tmp_path / "pts.npz"), "--near-radius", "4",
                       "--out", str(tmp_path / "near.zarr")])
    near = infer.open_output(tmp_path / "near.zarr")[0][:]
    for p in pts:
        sl = tuple(slice(int(np.floor(c - 4)), int(np.ceil(c + 4)) + 1) for c in p)
        np.testing.assert_array_equal(outs["whole"][sl], near[sl])
    with pytest.raises(SystemExit, match="seamless"):
        infer.main(base + ["--no-seamless", "--near-points", str(tmp_path / "pts.npz"), "--out", str(tmp_path / "x.zarr")])


def _write_volume(path, data, attrs=None):
    zarr = pytest.importorskip("zarr")
    try:
        g = zarr.open_group(str(path), mode="w", zarr_format=2)
    except TypeError:
        g = zarr.open_group(str(path), mode="w")
    a = g.create_array("0", shape=data.shape, chunks=(32, 32, 32), dtype="uint8") if hasattr(g, "create_array") else \
        g.create_dataset("0", shape=data.shape, chunks=(32, 32, 32), dtype="uint8")
    a[:] = data
    if attrs:
        g.attrs.update(attrs)
    return path


def _ome(scale, unit="micrometer"):
    ax = [{"name": n, "type": "space", **({"unit": unit} if unit else {})} for n in "zyx"]
    return {"multiscales": [{"version": "0.4", "axes": ax, "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [scale] * 3}]}]}]}


def test_output_is_ome_zarr_with_coverage(tmp_path, monkeypatch):
    zarr = pytest.importorskip("zarr")
    data = layered((64, 64, 64), seed=7)
    src = _write_volume(tmp_path / "vol.zarr", data, _ome(7.91))
    (tmp_path / "u.json").write_text(json.dumps({"points": UMB.tolist()}))
    monkeypatch.setattr(infer, "build_predictor", lambda a, device: fake_predictor)
    infer.main(["--volume", str(src), "--crop", "32", "--step", "16", "--umbilicus", str(tmp_path / "u.json"), "--device", "cpu",
                "--out", str(tmp_path / "o.zarr")])                     # no flag: seamless is the default (the entry)
    g = zarr.open_group(str(tmp_path / "o.zarr"), mode="r")
    assert g.attrs["ink3d"]["seamless"] is True and g.attrs["ink3d"]["entry"] is True
    ink, cov = g["ink"][:], g["coverage"][:]
    assert ink.dtype == np.uint8 and cov.dtype == np.uint8 and ink.shape == cov.shape == data.shape
    assert g["ink"].chunks == (128, 128, 128)
    ms = g.attrs["multiscales"]
    assert [m["datasets"][0]["path"] for m in ms] == ["ink", "coverage"]
    assert ms[0]["datasets"][0]["coordinateTransformations"][0]["scale"] == [7.91] * 3
    assert all(ax["unit"] == "micrometer" for ax in ms[0]["axes"])
    assert g.attrs["ink3d"]["spacing_source"] == "ome-zarr multiscales" and g.attrs["ink3d"]["mode"] == infer.ENTRY_MODE == "entry"
    # coverage = some crop's weight (ct > 60 in the fake predictor) was > 0 there; uncovered voxels have ink 0
    assert set(np.unique(cov)) <= {0, 1} and cov.any() and (cov == 0).any()
    assert (ink[cov == 0] == 0).all()
    assert cov[data > 60].all() and not cov[data <= 60].any(), "coverage = the predictor's weight > 0 (ct > 60 here)"
    # a second run with other settings into the same --out is refused
    with pytest.raises(SystemExit, match="other settings"):
        infer.main(["--volume", str(src), "--crop", "32", "--step", "16", "--umbilicus", str(tmp_path / "u.json"), "--device", "cpu",
                    "--no-seamless", "--out", str(tmp_path / "o.zarr")])


def test_unaligned_bounds_refused(tmp_path, monkeypatch):
    data = layered((160, 64, 64), seed=2)
    src = _write_volume(tmp_path / "vol.zarr", data)
    (tmp_path / "u.json").write_text(json.dumps({"points": UMB.tolist()}))
    monkeypatch.setattr(infer, "build_predictor", lambda a, device: fake_predictor)
    base = ["--volume", str(src), "--spacing-um", "9.0", "--crop", "32", "--step", "16", "--umbilicus", str(tmp_path / "u.json"),
            "--device", "cpu", "--seamless"]
    for extra in (["--zroi", "0", "50"], ["--zroi", "10", "128"], ["--bbox", "0", "0", "0", "128", "40", "64"], ["--block", "200"]):
        with pytest.raises(SystemExit, match="128-aligned"):
            infer.main(base + extra + ["--out", str(tmp_path / "x.zarr")])
    # aligned bounds and the volume end are accepted
    infer.main(base + ["--zroi", "128", "160", "--out", str(tmp_path / "a.zarr")])
    infer.main(base + ["--bbox", "0", "0", "0", "128", "64", "64", "--out", str(tmp_path / "b.zarr")])


def test_spacing_from_metadata_name_and_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, "build_predictor", lambda a, device: fake_predictor)
    data = layered((32, 32, 32), seed=1)
    (tmp_path / "u.json").write_text(json.dumps({"points": UMB.tolist()}))
    common = ["--crop", "256", "--umbilicus", str(tmp_path / "u.json"), "--device", "cpu", "--allow-empty"]
    # metadata 10 um: 256 x 10 um = 2.56 mm is refused although no --spacing-um is given
    v10 = _write_volume(tmp_path / "v10.zarr", data, _ome(10.0))
    with pytest.raises(SystemExit, match="2.5 mm"):
        infer.main(["--volume", str(v10), "--out", str(tmp_path / "o1.zarr")] + common)
    # a caller who claims 9.0 um is refused (10 % off the metadata)
    with pytest.raises(SystemExit, match="differs"):
        infer.main(["--volume", str(v10), "--spacing-um", "9.0", "--out", str(tmp_path / "o2.zarr")] + common)
    # open-data style: scale 1.0 without a unit -> the name decides; 9.366 um passes, a 1 %-close value is accepted
    vn = _write_volume(tmp_path / "20250821151531-9.366um-1.2m-113keV-masked.zarr", data, _ome(1.0, unit=None))
    assert infer.volume_spacing(str(vn))[1:] == (9.366, "volume name")
    assert infer.volume_spacing(str(vn), level=1)[0] == pytest.approx(18.732)
    infer.main(["--volume", str(vn), "--spacing-um", "9.40", "--out", str(tmp_path / "o3.zarr")] + common)
    with pytest.raises(SystemExit, match="differs"):
        infer.main(["--volume", str(vn), "--spacing-um", "8.64", "--out", str(tmp_path / "o4.zarr")] + common)
    # neither metadata nor name: --spacing-um is required
    vx = _write_volume(tmp_path / "plain.zarr", data)
    with pytest.raises(SystemExit, match="give --spacing-um"):
        infer.main(["--volume", str(vx), "--out", str(tmp_path / "o5.zarr")] + common)
    infer.main(["--volume", str(vx), "--spacing-um", "9.0", "--out", str(tmp_path / "o6.zarr")] + common)
    assert infer.spacing_from_name("https://x/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/") == 8.64


def test_crops_near_points_dedupe_matches_bruteforce():
    rng = np.random.default_rng(4)
    pts = rng.uniform(0, 600, (2000, 3))
    got = infer.crops_near_points(pts, 256, 128, 6.0)
    off = infer.grid_offset(256, 128)
    want = set()
    for p in pts:
        lo, hi = np.floor(p - 6).astype(int), np.ceil(p + 6).astype(int) + 1
        for cz in infer.crop_starts(lo[0], hi[0], 256, 128, True):
            for cy in infer.crop_starts(lo[1], hi[1], 256, 128, True):
                for cx in infer.crop_starts(lo[2], hi[2], 256, 128, True):
                    want.add((cz, cy, cx))
    assert got == want and off == -64


def test_bench_window_equals_infer_window():
    n = 32
    w3 = infer.window3d(n, torch.device("cpu")).double().numpy()
    idx = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing="ij"), -1)
    np.testing.assert_allclose(infer.window_at(idx, n), w3, rtol=1e-5)
    assert infer.window_at(np.array([[-0.5, 3.0, 3.0]]), n)[0] < 1e-2


def test_rank_auc_with_ties():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    from bench.metrics import auc, profile_metrics
    from ink3d.evaluate import roc_auc
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 500).astype(float); y = rng.random(500) < 0.4
    assert abs(auc(y, s) - roc_auc(s, y)) < 1e-9
    assert auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) == 0.75
    assert auc(np.array([0, 1, 0, 1]), np.ones(4)) == 0.5
    O = np.arange(-12, 13); ink = rng.random(400) < 0.3
    v = rng.random((len(O), 400)) * 0.2
    v[12, ink] += 0.5                       # ink only at the point
    v[0, :] = np.nan                        # a missing far offset is ignored
    m = profile_metrics(v, ink, O)
    assert m["point"] > 0.95 and m["max4"] > 0.9 and m["n"] == 400 and m["far_near_ink"] < 0.6


def test_score_zarr_samples_profile(tmp_path):
    zarr = pytest.importorskip("zarr")
    from bench.score_zarr import main as score_main
    # plane z = 40 with ink stripes in x >= 32; points on the plane, normal +z; the zarr holds 255 at z 39..41 where inked
    a = np.zeros((80, 64, 64), np.uint8)
    a[39:42, :, 32:] = 255
    z = zarr.open_array(str(tmp_path / "p.zarr"), mode="w", shape=a.shape, chunks=(32, 32, 32), dtype="uint8")
    z[:] = a
    rng = np.random.default_rng(1)
    yx = rng.uniform(4, 60, (500, 2))
    zyx = np.c_[np.full(500, 40.0), yx]
    np.savez(tmp_path / "points_t.npz", zyx=zyx, n=np.tile([1.0, 0, 0], (500, 1)), ink=yx[:, 1] >= 32)
    score_main(["--points", str(tmp_path / "points_t.npz"), "--zarr", str(tmp_path / "p.zarr"), "--out", str(tmp_path / "s.json"),
                "--save-profiles"])
    r = json.loads((tmp_path / "s.json").read_text())["sets"]["t"]
    assert r["point"] > 0.99 and r["max4"] > 0.99 and r["far_near_ink"] < 0.01 and r["n"] == 500
    prof = np.load(tmp_path / "s.t.npz")
    assert prof["v"].shape == (25, 500) and abs(prof["v"][12][yx[:, 1] >= 33].mean() - 1.0) < 1e-6


def test_bench_voxel_order_equals_infer_output():
    """bench0841 --voxel-order (vox_accumulate + vox_finish) reproduces infer.py --seamless output sampled by score_zarr."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bench.bench0841 import vox_accumulate, vox_finish
    from bench.score_zarr import sample_profile
    vol = ArrVolume(layered((64, 64, 64), seed=3))
    crop, step = 32, 16
    region = (8, 8, 8, 56, 56, 56)
    full = blend(vol, region, crop, step, ([], [], []), True)
    arr = np.zeros(vol.shape, np.uint8)
    arr[8:56, 8:56, 8:56] = full
    rng = np.random.default_rng(1)
    Z = rng.uniform(22, 42, (300, 3)); N = rng.normal(size=(300, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True)
    offs = (-3, 0, 2)
    ref = sample_profile(arr, Z, N, offs)
    num = np.zeros((len(offs), len(Z), 8)); den = np.zeros_like(num)
    R = 4
    starts = [infer.crop_starts(int(np.floor(Z[:, i].min() - R)), int(np.ceil(Z[:, i].max() + R)) + 1, crop, step, True) for i in range(3)]
    for cz in starts[0]:
        for cy in starts[1]:
            for cx in starts[2]:
                raw = vol.read(cz, cy, cx, crop, crop, crop)
                if (raw > 0).mean() < infer.MIN_FILL:
                    continue
                ct = torch.as_tensor(raw).float()
                uyx = infer.umbilicus_xy_at(UMB, cz + crop / 2)
                out = fake_predictor(ct, torch.tensor([uyx[0] - cy, uyx[1] - cx], dtype=torch.float32))
                lo = np.array([cz, cy, cx])
                sel = np.nonzero((Z >= lo - R).all(1) & (Z < lo + crop + R).all(1))[0]
                vox_accumulate(out["ink"], out["weight"], Z[sel], N[sel], lo, crop, offs, num, den, sel)
    got = vox_finish(num, den, Z, N, offs)
    assert np.abs(got - ref).max() < 1.5 / 255          # at most a uint8 rounding tie apart
    assert np.abs(got - ref).mean() < 1e-4


_KILL_SCRIPT = """
import os, signal, sys, json
sys.path.insert(0, {root!r}); sys.path.insert(0, {tests!r})
from ink3d import infer
from test_infer import fake_predictor
n = [0]
def pred(ct, umb):
    n[0] += 1
    if n[0] == {kill_at}:
        os.kill(os.getpid(), signal.SIGKILL)          # a hard kill in the middle of a block (as a spot interruption)
    return fake_predictor(ct, umb)
infer.build_predictor = lambda a, device: pred
infer.main(json.loads(sys.argv[1]))
"""


def test_resume_after_kill_equals_uninterrupted(tmp_path, monkeypatch):
    """--resume: a run killed with SIGKILL in the middle of a block, restarted with --resume, gives the same zarr (ink and
    coverage, bit for bit) as an uninterrupted run, and the restart does not recompute the blocks with a done marker."""
    import subprocess
    zarr = pytest.importorskip("zarr")
    data = layered((96, 64, 64), seed=11)
    src = _write_volume(tmp_path / "vol.zarr", data)
    (tmp_path / "u.json").write_text(json.dumps({"points": UMB.tolist()}))
    base = ["--volume", str(src), "--spacing-um", "9.0", "--crop", "32", "--step", "16", "--umbilicus", str(tmp_path / "u.json"),
            "--device", "cpu", "--block", "32", "--allow-unaligned", "--no-single-pass"]   # block markers (the block schedule)
    calls = [0]

    def counting(ct, umb):
        calls[0] += 1
        return fake_predictor(ct, umb)
    monkeypatch.setattr(infer, "build_predictor", lambda a, device: counting)
    infer.main(base + ["--out", str(tmp_path / "full.zarr")])
    full_calls = calls[0]
    ref = [arr[:] for arr in infer.open_output(tmp_path / "full.zarr")[:2]]
    nblocks = len(list((tmp_path / "full.zarr" / infer.DONE_DIR).glob("*.json")))
    assert nblocks == 3 * 2 * 2 and ref[0].any()
    # the killed run: a separate process, SIGKILLed by its predictor after about 60 % of the crops
    root = str(Path(__file__).resolve().parents[1])
    script = tmp_path / "kill.py"
    script.write_text(_KILL_SCRIPT.format(root=root, tests=str(Path(__file__).resolve().parent), kill_at=int(full_calls * 0.6)))
    out = tmp_path / "resumed.zarr"
    p = subprocess.run([sys.executable, str(script), json.dumps(base + ["--out", str(out)])], capture_output=True, text=True)
    assert p.returncode == -9, (p.returncode, p.stderr[-2000:])
    done = len(list((out / infer.DONE_DIR).glob("*.json")))
    assert 0 < done < nblocks, done
    assert not list((out / infer.DONE_DIR).glob(".*.tmp")), "no half-written marker"
    calls[0] = 0
    infer.main(base + ["--out", str(out), "--resume"])
    assert 0 < calls[0] < full_calls, "the resumed run skips the blocks with a done marker"
    got = [arr[:] for arr in infer.open_output(out)[:2]]
    np.testing.assert_array_equal(ref[0], got[0])
    np.testing.assert_array_equal(ref[1], got[1])
    assert sorted(zarr.open_group(str(out), mode="r").array_keys()) == ["coverage", "ink"], "zarr ignores the marker dir"
    # a second --resume computes nothing; markers of a --near-points run are not honoured by a run without it
    calls[0] = 0
    infer.main(base + ["--out", str(out), "--resume"])
    assert calls[0] == 0
    np.savez(tmp_path / "pts.npz", zyx=np.array([[60.0, 30.0, 30.0]]))
    near = tmp_path / "near.zarr"
    infer.main(base + ["--out", str(near), "--near-points", str(tmp_path / "pts.npz"), "--near-radius", "2"])
    calls[0] = 0
    infer.main(base + ["--out", str(near), "--resume"])
    assert calls[0] == full_calls
    np.testing.assert_array_equal(ref[0], infer.open_output(near)[0][:])


# ---------------------------------------------------------------------------------------------- single pass (ink3d/single_pass.py)
def _sp_setup(tmp_path, monkeypatch, shape=(128, 96, 96), seed=21, chunk=32):
    """A volume and base args with 32^3 output chunks (monkeypatched OUT_CHUNK), so a small volume has many chunks and the
    workers' boundary layers, chunk completion and merges are exercised; a counting stand-in predictor."""
    data = layered(shape, seed=seed)
    src = _write_volume(tmp_path / "vol.zarr", data)
    (tmp_path / "u.json").write_text(json.dumps({"points": UMB.tolist()}))
    monkeypatch.setattr(infer, "OUT_CHUNK", chunk)
    calls = [0]

    def counting(ct, umb):
        calls[0] += 1
        return fake_predictor(ct, umb)
    monkeypatch.setattr(infer, "build_predictor", lambda a, device: counting)
    base = ["--volume", str(src), "--spacing-um", "9.0", "--crop", "32", "--step", "16", "--umbilicus", str(tmp_path / "u.json"),
            "--device", "cpu"]
    return data, base, calls


def _read(o):
    ink, cov, _ = infer.open_output(o)
    return ink[:], cov[:]


def test_single_pass_bit_identical_to_block_schedule(tmp_path, monkeypatch):
    zarr = pytest.importorskip("zarr")
    data, base, calls = _sp_setup(tmp_path, monkeypatch)
    ref_o = tmp_path / "ref.zarr"
    infer.main(base + ["--no-single-pass", "--block", "32", "--out", str(ref_o)])        # the reference: block schedule
    ref = _read(ref_o); ref_calls = calls[0]
    assert ref[0].any() and (ref[1] == 0).any()
    grid = [infer.crop_starts(0, n, 32, 16, True) for n in data.shape]
    n_grid = len(grid[0]) * len(grid[1]) * len(grid[2])
    runs = {"w1": [(0, 1)], "w2": [(1, 2), (0, 2)], "w3": [(2, 3), (0, 3), (1, 3)], "w5": [(4, 5), (3, 5), (2, 5), (1, 5), (0, 5)],
            "w4_spill": [(0, 4), (3, 4), (1, 4), (2, 4)]}
    for name, ws in runs.items():
        o = tmp_path / f"{name}.zarr"
        calls[0] = 0
        for w, n in ws:                                   # workers one after another, in the order given (merges by the last)
            extra = ["--acc-ram-gb", "1e-6"] if name.endswith("spill") else []
            infer.main(base + ["--worker", str(w), "--workers", str(n), "--out", str(o)] + extra)
        got = _read(o)
        np.testing.assert_array_equal(ref[0], got[0], err_msg=name)
        np.testing.assert_array_equal(ref[1], got[1], err_msg=name)
        if name == "w1":
            sp_calls = calls[0]
        assert calls[0] == sp_calls, (name, calls[0], sp_calls)          # every non-empty grid crop once, whatever the split
        assert zarr.open_group(str(o), mode="r").attrs["ink3d"]["single_pass"] is True
        assert not list((o / "ink3d_sp").rglob("*.acc")), "scratch accumulators are deleted after the merge"
    assert sp_calls <= n_grid < ref_calls, (sp_calls, n_grid, ref_calls)
    # --zroi split into two runs (each run computes its own crops once), and an unaligned --bbox (one process)
    o = tmp_path / "zroi.zarr"
    infer.main(base + ["--zroi", "0", "64", "--out", str(o)])
    infer.main(base + ["--zroi", "64", "128", "--workers", "2", "--worker", "1", "--out", str(o)])
    infer.main(base + ["--zroi", "64", "128", "--workers", "2", "--worker", "0", "--out", str(o)])
    np.testing.assert_array_equal(ref[0], _read(o)[0])
    bb = ["--bbox", "5", "3", "7", "123", "90", "91", "--allow-unaligned"]
    infer.main(base + bb + ["--no-single-pass", "--block", "32", "--out", str(tmp_path / "bref.zarr")])
    infer.main(base + bb + ["--workers", "2", "--worker", "0", "--out", str(tmp_path / "bsp.zarr")])
    infer.main(base + bb + ["--workers", "2", "--worker", "1", "--out", str(tmp_path / "bsp.zarr")])
    np.testing.assert_array_equal(_read(tmp_path / "bref.zarr")[0], _read(tmp_path / "bsp.zarr")[0])
    np.testing.assert_array_equal(_read(tmp_path / "bref.zarr")[1], _read(tmp_path / "bsp.zarr")[1])
    # --near-points: the single pass gives the block schedule's --near-points output everywhere, and the full output near the points
    pts = np.array([[30.3, 20.6, 40.2], [70.0, 50.5, 12.4], [100.2, 80.0, 60.0]])
    np.savez(tmp_path / "pts.npz", zyx=pts)
    near = ["--near-points", str(tmp_path / "pts.npz"), "--near-radius", "4"]
    infer.main(base + near + ["--no-single-pass", "--block", "32", "--out", str(tmp_path / "nref.zarr")])
    for w in (1, 0):
        infer.main(base + near + ["--workers", "2", "--worker", str(w), "--out", str(tmp_path / "nsp.zarr")])
    nsp = _read(tmp_path / "nsp.zarr")[0]
    np.testing.assert_array_equal(_read(tmp_path / "nref.zarr")[0], nsp)
    for p in pts:
        sl = tuple(slice(int(np.floor(c - 4)), int(np.ceil(c + 4)) + 1) for c in p)
        np.testing.assert_array_equal(ref[0][sl], nsp[sl])
    # a finished worker restarted with --resume computes nothing
    calls[0] = 0
    infer.main(base + ["--worker", "0", "--workers", "2", "--out", str(tmp_path / "w2.zarr"), "--resume"])
    assert calls[0] == 0
    with pytest.raises(SystemExit, match="crop = 2 x --step"):
        infer.main(base + ["--crop", "32", "--step", "8", "--workers", "2", "--out", str(tmp_path / "bad.zarr")])


_SP_KILL_SCRIPT = """
import os, signal, sys, json
sys.path.insert(0, {root!r}); sys.path.insert(0, {tests!r})
from ink3d import infer
from test_infer import fake_predictor
infer.OUT_CHUNK = 32
n = [0]
def pred(ct, umb):
    n[0] += 1
    if n[0] == {kill_at}:
        os.kill(os.getpid(), signal.SIGKILL)          # a hard kill in the middle of the sweep (as a spot interruption)
    return fake_predictor(ct, umb)
infer.build_predictor = lambda a, device: pred
infer.main(json.loads(sys.argv[1]))
"""


@pytest.mark.parametrize("ram", ["16", "1e-6"])
def test_single_pass_resume_after_kill_equals_uninterrupted(tmp_path, monkeypatch, ram):
    """A single-pass worker killed with SIGKILL (checkpoints every 7 crops; with ram 1e-6 every chunk spills at once) and
    restarted with --resume gives the block schedule's zarr bit for bit, and the restart skips the checkpointed crops."""
    import subprocess
    data, base, calls = _sp_setup(tmp_path, monkeypatch, seed=23)
    infer.main(base + ["--no-single-pass", "--block", "32", "--out", str(tmp_path / "ref.zarr")])
    ref = _read(tmp_path / "ref.zarr")
    out = tmp_path / "sp.zarr"
    args = base + ["--workers", "2", "--ckpt-crops", "7", "--acc-ram-gb", ram, "--out", str(out)]
    calls[0] = 0
    infer.main(args + ["--worker", "0"])                        # worker 0 finishes; its boundary layers wait for worker 1
    w0_calls = calls[0]
    root = str(Path(__file__).resolve().parents[1])
    script = tmp_path / "kill.py"
    script.write_text(_SP_KILL_SCRIPT.format(root=root, tests=str(Path(__file__).resolve().parent), kill_at=int(w0_calls * 0.6)))
    p = subprocess.run([sys.executable, str(script), json.dumps(args + ["--worker", "1"])], capture_output=True, text=True)
    assert p.returncode == -9, (p.returncode, p.stderr[-2000:])
    prog = list((out / "ink3d_sp").rglob("w1/progress.json"))
    assert prog and json.loads(prog[0].read_text())["ord"] >= 0, "a checkpoint was written before the kill"
    calls[0] = 0
    infer.main(args + ["--worker", "1", "--resume"])
    assert 0 < calls[0] < int(w0_calls * 0.6) + w0_calls, calls[0]
    got = _read(out)
    np.testing.assert_array_equal(ref[0], got[0])
    np.testing.assert_array_equal(ref[1], got[1])
    assert not list((out / "ink3d_sp").rglob("*.acc"))
