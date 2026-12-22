"""Run your own 3D crop model through ink3d's single-pass, resumable, multi-worker inference. CPU, about a minute.

  python docs/examples/own_predictor.py            # needs only requirements.txt; no GPU, no weights, no download

A predictor is a function (ct, umb) -> {"ink": tensor, "weight": tensor}:
  ct      float32 tensor (crop, crop, crop), raw CT values 0..255 of one crop
  umb     tensor (y, x): the scroll's centre in this crop's coordinates, or None when no --umbilicus is given
  ink     tensor of the same shape, probability 0..1
  weight  optional, > 0 where the model has an opinion; other voxels get no vote in the blend and coverage 0
Give it to infer.py by replacing infer.build_predictor, as below; every option of infer.py (--zroi, --bbox, --worker,
--workers, --resume, --acc-ram-gb) then works with your model. The model here is a stand-in (a threshold), not an ink model.

The script writes a small synthetic volume, runs it with the block schedule and with the single pass (2 workers), and
checks that both outputs are bit-identical and that the single pass computed fewer crops.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ink3d import infer  # noqa: E402

CROP, STEP, SIDE = 64, 32, 256


def my_predictor(ct, umb):
    ink = torch.sigmoid((ct / 255 - 0.5) * 4 + ct.mean() / 255)      # depends on the whole crop, so crop choice matters
    return {"ink": ink, "weight": (ct > 60).float()}


def run(volume, out, *extra):
    """infer.py's main with my_predictor; returns the number of crops it computed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        infer.main(["--volume", str(volume), "--spacing-um", "9.366", "--zroi", "0", str(SIDE), "--crop", str(CROP), "--step", str(STEP),
                    "--device", "cpu", "--out", str(out), *extra])
    done = [json.loads(s) for s in buf.getvalue().splitlines() if s.startswith('{"done"')]
    return sum(d["crops"] for d in done)


def main():
    infer.build_predictor = lambda args, device: my_predictor
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        z, y, x = np.meshgrid(*[np.arange(SIDE)] * 3, indexing="ij")
        ct = 120 + 100 * np.sin((np.hypot(y - 90, x - 110) + 0.05 * z) / 3) + np.random.default_rng(0).normal(0, 20, z.shape)
        vol = tmp / "synthetic-9.366um-demo.zarr"
        g = zarr.open_group(str(vol), mode="w", zarr_format=2)
        a = g.create_array("0", shape=ct.shape, chunks=(128,) * 3, dtype="u1")
        a[:] = np.clip(ct, 0, 255).astype(np.uint8)

        blocks = run(vol, tmp / "blocks.zarr", "--no-single-pass", "--block", "128")
        single = run(vol, tmp / "single.zarr", "--workers", "2", "--worker", "0")
        single += run(vol, tmp / "single.zarr", "--workers", "2", "--worker", "1", "--resume")
        for name in ("ink", "coverage"):
            p, q = (zarr.open_group(str(tmp / f), mode="r")[name][:] for f in ("blocks.zarr", "single.zarr"))
            assert p.any() and np.array_equal(p, q), f"{name} differs"
    print(f"identical output; crops computed: block schedule {blocks}, single pass {single} ({blocks / single:.2f}x more with blocks)")
    assert single < blocks


if __name__ == "__main__":
    main()
