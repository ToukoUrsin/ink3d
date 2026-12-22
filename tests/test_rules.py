"""Rule-fit tests for the 3D Ink Prize input restriction: at inference the model sees one crop of at most 2.5 mm a side
plus the scroll's umbilicus, nothing else (no mesh, no segmentation, no neighbouring data, no state between crops).

CPU (always). These tests STUB the networks: the predictor is a fake (test_run_block_reads_only_crops) or the entry's
build_incrop wiring with a RecordingBridge in place of ink3d.incrop.IncropBridge, so the real networks and the vendored
incrop_3d_ink code are not run here; they check what infer.py hands to each stage:
- run_block reads the scan only in crop-sized blocks and calls the predictor with exactly (crop, 2 umbilicus numbers);
- end to end through infer.main with the entry's predictor wiring (build_incrop, mode entry, and alt_argus (argus-v3) and
  alt_argus_fast, also under their old names quality_rv3 / quality / fast) and
  the recording stand-in: every stage call gets the current crop's CT (identical to the scan at the crop's position) and
  the umbilicus in that crop's frame, and nothing else that is volume-sized; the umbilicus is required;
- crops larger than 2.5 mm are refused.
GPU (marked gpu; skipped without CUDA + weights unless INK3D_REQUIRE_GPU=1, as env/repro.sh sets, which makes it fail).
These run the REAL predictor (IncropBridge with the pinned weights, mode entry = the entry; reader-v3 only, so the
default image (no argus-v3) runs them):
- on a real PHerc0841 crop (centre of the first #2877 tile, bench/tiles2877_bbox.json) it returns non-zero ink, and its
  output does not depend on other crops processed in between;
- crop locality end to end: the same real 256^3 crop is embedded in two different volumes (different neighbouring
  crops, different position in the volume) and run through infer.main; the output inside that crop is the same in
  both (up to CUDA atomic-add order, see the test).
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from ink3d import infer
from ink3d.volume import read_padded

ROOT = Path(__file__).resolve().parents[1]


class SpyVolume:
    def __init__(self, shape, seed=0):
        self.shape = shape; self.reads = []
        self.data = (np.random.default_rng(seed).random(shape) * 255).astype(np.uint8)

    def read(self, z0, y0, x0, dz, dy, dx, fill=0):
        self.reads.append((z0, y0, x0, dz, dy, dx))
        return read_padded(self.data, (z0, y0, x0, z0 + dz, y0 + dy, x0 + dx), fill)


def test_run_block_reads_only_crops(tmp_path):
    crop, step = 32, 16
    vol = SpyVolume((80, 80, 80)); calls = []
    (tmp_path / "u.json").write_text(json.dumps({"control_points": [{"x": 40.0, "y": 40.0, "z": float(z)} for z in range(0, 81, 20)]}))
    umb = infer.load_umbilicus(str(tmp_path / "u.json"))

    def pred(ct, umb_crop):
        calls.append((tuple(ct.shape), tuple(umb_crop.shape)))
        return {"ink": torch.full_like(ct, 0.5), "weight": torch.ones_like(ct)}

    for seamless in (False, True):
        vol.reads.clear(); calls.clear()
        arr, n = infer.run_block(pred, vol, (0, 0, 0, 80, 80, 80), crop, step, umb, torch.device("cpu"), seamless=seamless)
        assert n == len(calls) > 0 and len(vol.reads) >= n   # reads with < 2 % non-zero CT are skipped (volume corners)
        assert all(r[3:] == (crop, crop, crop) for r in vol.reads), "every read of the scan is exactly one crop"
        assert all(c == ((crop,) * 3, (2,)) for c in calls), "predictor gets the crop and the umbilicus (y, x) only"
        assert arr.shape == (80, 80, 80) and (arr == 128).all()


class RecordingBridge:
    """Stand-in for ink3d.incrop.IncropBridge with the same methods; records what each network stage receives."""
    log = []

    def __init__(self, weights_dir, readers=("readerv3",), device="cuda", m7=None):
        RecordingBridge.log.append(("init", readers))

    def surface(self, ct, umb_yx, m7_union=0.0, mode="w27"):
        RecordingBridge.log.append(("surface", ct.detach().clone(), umb_yx.detach().clone(), mode))
        S = ct.shape[0]
        z, y, x = torch.meshgrid(*(torch.arange(S, dtype=torch.float32),) * 3, indexing="ij")
        return ("sheets", (ct > 128).float())

    def read_fast(self, ct, sheets, reader="argusv3", syms=(0,), batch=16, ctx=0):
        RecordingBridge.log.append(("read_fast", ct.detach().clone(), reader, tuple(syms), ctx))
        return sheets[1] * 0.8

    def read(self, ct, sheets, readers=None, syms=(0,), shifts=(0,), combine="mean", norm=""):
        RecordingBridge.log.append(("read", ct.detach().clone()))
        return sheets[1] * 0.8

    def splat(self, prob, sheets, slab=None, gate=None, ct=None, gate_tol=1.0):
        RecordingBridge.log.append(("splat", None if ct is None else ct.detach().clone(), slab))
        return prob, sheets[1]


@pytest.mark.parametrize("mode", ["alt_argus_fast", "alt_argus", "entry", "fast", "quality", "quality_rv3"])
def test_entry_predictor_sees_only_its_crop_and_umbilicus(tmp_path, monkeypatch, mode):
    """CPU, networks stubbed by RecordingBridge (see the module docstring)."""
    zarr = pytest.importorskip("zarr")
    import ink3d.incrop
    monkeypatch.setattr(ink3d.incrop, "IncropBridge", RecordingBridge)
    RecordingBridge.log = []
    rng = np.random.default_rng(0)
    data = (rng.random((64, 64, 64)) * 255).astype(np.uint8)
    a = zarr.open_array(str(tmp_path / "v.zarr" / "0"), mode="w", shape=data.shape, chunks=(32, 32, 32), dtype="uint8")
    a[:] = data
    umb = [[0.0, 20.0, 30.0], [64.0, 22.0, 28.0]]
    (tmp_path / "u.json").write_text(json.dumps({"points": umb}))
    reads = []
    real_read = infer.Volume.read

    def spy_read(self, z0, y0, x0, dz, dy, dx, fill=0):
        reads.append((z0, y0, x0, dz, dy, dx))
        return real_read(self, z0, y0, x0, dz, dy, dx, fill)
    monkeypatch.setattr(infer.Volume, "read", spy_read)
    infer.main(["--volume", str(tmp_path / "v.zarr"), "--spacing-um", "9.0", "--crop", "32", "--step", "16", "--mode", mode,
                "--umbilicus", str(tmp_path / "u.json"), "--device", "cpu", "--seamless", "--out", str(tmp_path / "o.zarr")])
    surf = [e for e in RecordingBridge.log if e[0] == "surface"]
    assert all(r[3:] == (32, 32, 32) for r in reads), "every read of the scan is exactly one crop"
    reads = [r for r in reads if (read_padded(data, (*r[:3], *(np.array(r[:3]) + 32))) > 0).mean() >= infer.MIN_FILL]
    assert len(surf) == len(reads) > 0
    uarr = np.asarray(umb)
    for (_, ct, u, smode), (z0, y0, x0, *_s) in zip(surf, reads):
        np.testing.assert_array_equal(ct.numpy(), read_padded(data, (z0, y0, x0, z0 + 32, y0 + 32, x0 + 32)).astype(np.float32))
        zc = z0 + 16
        exp = [np.interp(zc, uarr[:, 0], uarr[:, 1]) - y0, np.interp(zc, uarr[:, 0], uarr[:, 2]) - x0]
        np.testing.assert_allclose(u.numpy(), exp, atol=1e-4)
        assert smode == infer.INCROP_MODES[infer.canonical_mode(mode)]["surface_mode"]
    # every stage gets the same crop's CT, nothing larger
    i = 0
    for e in RecordingBridge.log[1:]:
        if e[0] == "surface":
            cur = e[1]; i += 1
        elif e[1] is not None:
            assert e[1].shape == (32, 32, 32) and torch.equal(e[1], cur), e[0]
    reads_fast = [e for e in RecordingBridge.log if e[0] == "read_fast"]
    cm = infer.canonical_mode(mode)
    syms = (0,) if cm == "alt_argus_fast" else tuple(range(8))
    assert reads_fast and all(e[3] == syms and e[4] == -1 for e in reads_fast), "alt_argus_fast = no TTA, entry/alt_argus = TTA x8; full context"
    reader = "readerv3" if cm == "entry" else "argusv3"      # entry (old name quality_rv3) = reader-v3; alt_argus*: argus-v3
    assert all(e[2] == reader for e in reads_fast) and RecordingBridge.log[0] == ("init", (reader,))
    assert all(e[2] == [-4, 3] for e in RecordingBridge.log if e[0] == "splat")
    out, _, attrs = infer.open_output(tmp_path / "o.zarr")
    assert out[:].any()
    assert attrs["ink3d"]["mode"] == cm and attrs["ink3d"]["entry"] == (cm == "entry")   # old names are recorded as the new ones

    class A: mode = infer.ENTRY_MODE; incrop_cfg = ""; weights_dir = "w"
    pred = infer.build_incrop(A(), torch.device("cpu"))
    with pytest.raises(SystemExit, match="umbilicus"):
        pred(torch.zeros(32, 32, 32), None)


def test_crop_larger_than_2p5mm_refused(tmp_path):
    with pytest.raises(SystemExit, match="2.5 mm"):
        infer.main(["--volume", str(tmp_path), "--spacing-um", "9.362", "--crop", "300", "--out", str(tmp_path / "o.zarr")])
    assert 256 * 9.366 <= 2500


WEIGHTS = Path(os.environ.get("INK3D_CACHE", "weights"))
REQUIRE = os.environ.get("INK3D_REQUIRE_GPU") == "1"
HAVE_GPU = torch.cuda.is_available() and (WEIGHTS / "atlas-mini-h.safetensors").exists()


@pytest.mark.gpu
@pytest.mark.skipif(not HAVE_GPU and not REQUIRE, reason="needs CUDA + weights (INK3D_REQUIRE_GPU=1 turns this into a failure)")
def test_entry_predictor_real_crop_nonzero_and_stateless():
    assert HAVE_GPU, "INK3D_REQUIRE_GPU=1 but CUDA or the weights are missing"
    from ink3d.volume import Volume
    bb = json.loads((ROOT / "bench" / "tiles2877_bbox.json").read_text())
    tiles = [t for s in bb["segments"].values() for t in s["tiles"]]
    vol = Volume(bb["volume"], 0)
    umb = infer.load_umbilicus(str(ROOT / "bench" / "umb0841.json"))
    dev = torch.device("cuda")

    class A: mode = infer.ENTRY_MODE; incrop_cfg = ""; weights_dir = str(WEIGHTS)
    pred = infer.build_incrop(A(), dev)

    def crop_at(c):
        o = np.asarray(c) - 128
        ct = torch.from_numpy(vol.read(*o, 256, 256, 256)).to(dev).float()
        u = infer.umbilicus_xy_at(umb, o[0] + 128)
        return ct, torch.tensor([u[0] - o[1], u[1] - o[2]], device=dev, dtype=torch.float32)
    c0, c1 = crop_at(tiles[0]["centre"]), crop_at(tiles[3]["centre"])
    o1 = {k: v.clone() for k, v in pred(*c0).items()}
    pred(*c1)
    o2 = pred(*c0)
    assert o1["ink"].shape == (256, 256, 256)
    cov = o1["weight"] > 0
    assert cov.float().mean() > 0.005, "the in-crop surface found sheets on a labelled papyrus crop"
    assert o1["ink"][cov].max() > 0.5 and (o1["ink"][cov] > 0.3).float().mean() > 1e-3, \
        "the entry (mode entry) predicts ink somewhere on a labelled #2877 crop"
    assert torch.allclose(o1["ink"], o2["ink"], atol=1e-3), "a crop's output must not depend on previously processed crops"
    assert torch.equal(o1["weight"] > 0, o2["weight"] > 0)


@pytest.mark.gpu
@pytest.mark.skipif(not HAVE_GPU and not REQUIRE, reason="needs CUDA + weights (INK3D_REQUIRE_GPU=1 turns this into a failure)")
def test_entry_crop_output_independent_of_surroundings(tmp_path):
    """REAL predictor (mode entry = the entry, the default), end to end through infer.main. One real 256^3 PHerc0841 crop C (centre of the first
    #2877 tile) is embedded in two local volumes:
      A: 512 x 256 x 512, C at (256, 0, 0); neighbours = real crops from two other #2877 tiles and C flipped in z
      B: 256 x 512 x 512, C at (0, 256, 256); neighbours = real crops from two other tiles and C transposed (y<->x)
    i.e. different neighbouring crops and a different position in the volume. Both runs use --crop 256 --step 256:
    with step = crop every voxel is covered by exactly one crop, so the crop's core is the whole crop and the output
    there is C's own prediction, blended by nothing else. (At the default step 128 a voxel also gets the 7 overlapping
    crops, which differ by design between A and B; tests/test_infer.py covers that blending.) The umbilicus files put
    the axis at the same place in C's own frame. The outputs inside C must be the same: exactly the same coverage, and
    ink equal up to the order of CUDA float atomic adds in the splat (index_add_), i.e. at most 1/255 apart on at most
    0.1 % of the voxels."""
    assert HAVE_GPU, "INK3D_REQUIRE_GPU=1 but CUDA or the weights are missing"
    import zarr
    from ink3d.volume import Volume
    bb = json.loads((ROOT / "bench" / "tiles2877_bbox.json").read_text())
    tiles = [t for s in bb["segments"].values() for t in s["tiles"]]
    vol = Volume(bb["volume"], 0)

    def real(i):
        o = np.asarray(tiles[i]["centre"]) - 128
        return np.asarray(vol.read(*o, 256, 256, 256))
    C = real(0)
    assert (C > 0).mean() > 0.5
    n1, n2 = real(2), real(4)
    umb_c = np.array([300.0, -900.0])                 # axis position in C's own (y, x) frame (outside the crop, as usual)

    def make(name, shape, pos, neighbours):
        data = np.zeros(shape, np.uint8)
        cells = [(z, y, x) for z in range(0, shape[0], 256) for y in range(0, shape[1], 256) for x in range(0, shape[2], 256)]
        others = [c for c in cells if c != pos]
        for c, nb in zip(others, neighbours * 4):
            data[c[0]:c[0] + 256, c[1]:c[1] + 256, c[2]:c[2] + 256] = nb
        data[pos[0]:pos[0] + 256, pos[1]:pos[1] + 256, pos[2]:pos[2] + 256] = C
        g = zarr.open_group(str(tmp_path / f"{name}-9.366um-.zarr"), mode="w")
        a = g.create_array("0", shape=shape, chunks=(128, 128, 128), dtype="uint8") if hasattr(g, "create_array") else \
            g.create_dataset("0", shape=shape, chunks=(128, 128, 128), dtype="uint8")
        a[:] = data
        u = [[z, pos[1] + umb_c[0], pos[2] + umb_c[1]] for z in (-10000.0, 10000.0)]   # vertical axis, same in C's frame
        (tmp_path / f"{name}_umb.json").write_text(json.dumps({"points": u}))
        out = tmp_path / f"{name}_out.zarr"
        infer.main(["--volume", str(tmp_path / f"{name}-9.366um-.zarr"), "--umbilicus", str(tmp_path / f"{name}_umb.json"),
                    "--weights-dir", str(WEIGHTS), "--crop", "256", "--step", "256", "--seamless", "--out", str(out)])
        ink, cov, attrs = infer.open_output(out)
        assert attrs["ink3d"]["mode"] == infer.ENTRY_MODE == "entry" and attrs["ink3d"]["spacing_um"] == 9.366
        sl = tuple(slice(p, p + 256) for p in pos)
        return np.asarray(ink[sl]), np.asarray(cov[sl]), np.asarray(ink[:]), data
    ia, ca, fa, da = make("A", (512, 256, 512), (256, 0, 0), [n1, n2, C[::-1].copy()])
    ib, cb, fb, db = make("B", (256, 512, 512), (0, 256, 256), [n2, n1, C.transpose(0, 2, 1).copy()])
    assert ca.mean() > 0.005 and ia[ca > 0].max() > 128, "the real predictor finds sheets and ink in the crop"
    np.testing.assert_array_equal(ca, cb)
    d = np.abs(ia.astype(np.int16) - ib.astype(np.int16))
    assert d.max() <= 1 and (d > 0).mean() <= 1e-3, (int(d.max()), float((d > 0).mean()))
    # the surroundings really differ: C's face neighbours are other crops in A and B, and the volumes differ in shape
    assert da.shape != db.shape and not np.array_equal(da[:256, :, :256], db[:256, :256, :256])


def test_atlas_windows_check_flags_reserved(tmp_path):
    """bench/check_atlas_windows.py: windows past z_reserved_exact, on a whole_volume_reserved scan, or on an unlisted scan of a
    reserved scroll are violations (reported with a reason, no crash); windows elsewhere are not."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("caw", Path(__file__).resolve().parents[1] / "bench" / "check_atlas_windows.py")
    caw = importlib.util.module_from_spec(spec); spec.loader.exec_module(caw)
    R = json.loads((Path(__file__).resolve().parents[1] / "ink3d" / "reserved.json").read_text())["volumes"]
    whole = next(k for k, v in R.items() if v.get("whole_volume_reserved"))
    part = next(k for k, v in R.items() if not v.get("whole_volume_reserved"))
    s = R[part]["scroll"]
    W = [{"scroll": R[whole]["scroll"], "scan": f"https://x/{R[whole]['scroll']}/volumes/{whole}-x.zarr/0", "low": [0, 0, 0]},
         {"scroll": s, "scan": f"https://x/{s}/volumes/{part}-x.zarr/0", "low": [0, 0, R[part]["z_reserved_exact"] - 100]},
         {"scroll": s, "scan": f"https://x/{s}/volumes/{part}-x.zarr/0", "low": [0, 0, R[part]["z_reserved_exact"] - 128]},
         {"scroll": s, "scan": f"https://x/{s}/volumes/20990101000000-x.zarr/0", "low": [0, 0, 0]},
         {"scroll": "PHerc0841", "scan": "https://x/PHerc0841/volumes/20250821151531-x.zarr/0", "low": [0, 0, 99999]}]
    out = caw.check(W, R)
    assert len(out["violations"]) == 3 and all("reason" in v for v in out["violations"])
    from collections import Counter
    assert out["scrolls"] == dict(Counter(w["scroll"] for w in W))
