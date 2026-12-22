"""Figure of the 3D output: CT slices with the predicted ink overlaid where ink > --threshold (default 0.5), an axial z
slice and a y-z cut, each with a 1 mm scale bar.
  python bench/fig_volume.py VOLUME_URL INK_ZARR z0 y0 x0 z1 y1 x1 OUT.png [--threshold 0.5] [--axial-only] [--z Z]
                             [--level L] [--title TEXT]
INK_ZARR: an infer.py output (OME-Zarr group; its "ink" array is shown) or a bare uint8 zarr array.
--z: the axial slice (default the middle of z0..z1). --level L: read the CT at OME-Zarr level L (2^L coarser) and take
every 2^L-th ink voxel (for whole cross-sections: a level-0 slice of a whole scroll is ~8k x 8k voxels).
The voxel spacing for the scale bar comes from the ink zarr's ink3d attributes (spacing_um), else from the volume
(ink3d.infer.volume_spacing). Threshold 0.5: the ink probability the reader calls ink; continuous values are in the zarr."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, Path(__file__).resolve().parents[1].as_posix())
from ink3d.infer import open_output, volume_spacing  # noqa: E402
from ink3d.volume import Volume  # noqa: E402


def panel(ct, ik, title, thr, px_mm):
    ct = ct.astype(np.float32); lo, hi = np.percentile(ct[ct > 0], [1, 99.5]) if (ct > 0).any() else (0, 255)
    g = np.clip((ct - lo) / (hi - lo + 1e-6), 0, 1)
    a = (ik.astype(np.float32) / 255.0 > thr).astype(np.float32) * 0.85     # ink above the threshold, solid orange
    rgb = np.stack([g * (1 - a) + a, g * (1 - a) + a * 0.55, g * (1 - a)], -1)
    im = Image.fromarray((rgb * 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
    dr.text((6, 4), title, fill=(255, 255, 0))
    L = int(round(px_mm)); y = im.height - 12
    if L < im.width - 12:
        dr.rectangle([8, y, 8 + L, y + 4], fill=(255, 255, 255)); dr.text((8, y - 13), "1 mm", fill=(255, 255, 255))
    return im


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("volume"); ap.add_argument("ink"); ap.add_argument("bbox", type=int, nargs=6); ap.add_argument("out")
    ap.add_argument("--threshold", type=float, default=0.5); ap.add_argument("--axial-only", action="store_true")
    ap.add_argument("--z", type=int, default=None); ap.add_argument("--level", type=int, default=0); ap.add_argument("--title", default="")
    a = ap.parse_args(argv)
    z0, y0, x0, z1, y1, x1 = a.bbox
    ink, _, attrs = open_output(a.ink)
    sp = (attrs.get("ink3d") or {}).get("spacing_um") or volume_spacing(a.volume, 0, None)[0]
    f = 1 << a.level
    v = Volume(a.volume, a.level)
    px_mm = 1000.0 / (sp * f)
    zc = a.z if a.z is not None else (z0 + z1) // 2
    xc = (x0 + x1) // 2
    ct = v.read(zc // f, y0 // f, x0 // f, 1, (y1 - y0) // f, (x1 - x0) // f)[0]
    ik = np.asarray(ink[zc, y0:y1, x0:x1])[::f, ::f][:ct.shape[0], :ct.shape[1]]
    tag = f", level {a.level} (x{f} coarser)" if a.level else ""
    panels = [panel(ct, ik, f"{a.title}z={zc} (axial){tag}, ink > {a.threshold:g} in orange", a.threshold, px_mm)]
    if not a.axial_only:
        ctc = v.read(z0 // f, y0 // f, xc // f, (z1 - z0) // f, (y1 - y0) // f, 1)[:, :, 0]
        ikc = np.asarray(ink[z0:z1, y0:y1, xc])[::f, ::f][:ctc.shape[0], :ctc.shape[1]]
        panels.append(panel(ctc, ikc, f"x={xc} (y-z cut)", a.threshold, px_mm))
    W = sum(p.width for p in panels) + 10 * (len(panels) - 1); H = max(p.height for p in panels)
    fig = Image.new("RGB", (W, H), (30, 30, 30)); x = 0
    for p in panels:
        fig.paste(p, (x, 0)); x += p.width + 10
    fig.save(a.out)
    print("wrote", a.out, {"spacing_um": sp, "level": a.level, "px_per_mm": round(px_mm, 2), "z": zc, "threshold": a.threshold,
                           "ink_gt_thr_frac": float((ik > a.threshold * 255).mean())})


if __name__ == "__main__":
    main()
