"""Compose docs/fig_1447_w058.png: top = the human ink labels of PHerc1447 w058 (HF YoussefMoNader refined labels) in the
window rows R0-R1, cols C0-C1 of the label canvas, resized to the render's size (PIL default resampling), grey (60) where
the label mask is 0; bottom = bench/render_seg.py's bridge_max.png (ours, max over -4..+4 along the label-mesh normal) of
the same window at --ds. Title bands 20 px; a 1 mm scale bar in each panel (label-canvas pixels taken as one voxel of
--um micrometres, so 1 mm = 1000 / (um x ds) panel pixels). Also writes fig_1447_w058_stats.json next to the figure: the
AUC of ours (render.npz bmax) at the labelled pixels of the panel (label > 127 = ink). The render: bench/render_1447_w058.sh.
  python bench/compose_fig_1447.py RENDER_DIR LABELS_DIR OUT_PNG [--window 2700 3900 1000 3800] [--ds 2] [--um 8.64]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d.evaluate import roc_auc  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def scale_bar(dr, x, y, px, font, fill=230):
    dr.rectangle([x, y, x + int(round(px)), y + 4], fill=fill)
    dr.text((x, y - 13), "1 mm", fill=fill, font=font)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("render"); ap.add_argument("labels"); ap.add_argument("out")
    ap.add_argument("--window", type=int, nargs=4, default=[2700, 3900, 1000, 3800], metavar=("R0", "R1", "C0", "C1"))
    ap.add_argument("--ds", type=int, default=2); ap.add_argument("--um", type=float, default=8.64)
    ap.add_argument("--name", default="PHerc1447 w058")
    a = ap.parse_args(argv)
    rd, ld, outp = Path(a.render), Path(a.labels), Path(a.out)
    r0, r1, c0, c1 = a.window
    ours = Image.open(rd / "bridge_max.png").convert("L"); W, H = ours.size
    box = (c0, r0, c1, r1)
    lab = Image.open(ld / "inklabels.png").convert("L").crop(box).resize((W, H))
    msk = Image.open(ld / "mask.png").convert("L").crop(box).resize((W, H), Image.BOX)
    L = np.array(lab); M = np.array(msk) > 0
    top = np.where(M, L, 60).astype(np.uint8)
    st = json.loads((rd / "stats.json").read_text()) if (rd / "stats.json").exists() else {}
    zr = st.get("z_range")
    zt = f" (z ~{zr[0] / 1000:.1f}k-{zr[1] / 1000:.1f}k)" if zr else ""
    band = 20
    canvas = Image.new("L", (W, 2 * (H + band)), 40)
    canvas.paste(Image.fromarray(top), (0, band)); canvas.paste(ours, (0, 2 * band + H))
    dr = ImageDraw.Draw(canvas); font = ImageFont.load_default()
    dr.text((6, 4), f"{a.name}{zt}: human labels (HF YoussefMoNader, CC BY-NC; grey = unlabelled)", fill=230, font=font)
    dr.text((6, H + band + 4), "ours, mesh-free 3D output (the entry, reader-v3) sampled on the label mesh, max over -4..+4 voxels", fill=230, font=font)
    px_mm = 1000.0 / (a.um * a.ds)
    for y0 in (band + H, 2 * band + 2 * H):
        scale_bar(dr, 10, y0 - 12, px_mm, font)
    canvas.save(outp)
    r = np.load(rd / "render.npz"); bmax = r["bmax"][:H, :W]
    Lf = np.array(Image.open(ld / "inklabels.png").convert("L"))[r0:r1:a.ds, c0:c1:a.ds][:H, :W]
    Mf = (np.array(Image.open(ld / "mask.png").convert("L"))[r0:r1:a.ds, c0:c1:a.ds] > 0)[:H, :W]
    ok = Mf & np.isfinite(bmax)
    res = {"panel_px": [H, W], "window_rows_cols": [r0, r1, c0, c1], "ds": a.ds, "scale_bar_px_per_mm": round(px_mm, 2),
           "labelled_px": int(Mf.sum()), "labelled_and_covered_px": int(ok.sum()), "ink_frac": float((Lf[ok] > 127).mean()),
           "auc_max4_at_labelled_px": float(roc_auc(bmax[ok], Lf[ok] > 127)),
           "coverage_of_labelled_px": float(ok.sum() / max(Mf.sum(), 1)), "render_stats": st}
    (outp.parent / (outp.stem + "_stats.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
