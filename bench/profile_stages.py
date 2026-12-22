"""Per-stage time profile of the entry's crop predictor on real #2877 crops (PHerc0841, 9.366 um), GPU.

For N crops of infer.py's global grid around the #2877 evaluation tiles (bench/tiles2877_bbox.json) and each --modes
mode (infer.INCROP_MODES), times with torch.cuda.synchronize():
  fetch    reading the 256^3 crop from the S3 zarr (network; once per crop, shared by the modes)
  surface  atlas-mini-h surface band + normals (IncropBridge.predict_surface)
  sheets   height-field sheet splitting (incrop-3d-ink split_sheets)
  read     reader on the sheets (IncropBridge.read_fast) with the entry's CPU normaliser (villa normalize_flat_patch,
           incrop.NORM_MODE = "cpu")
  read_gpu_norm  the same read with the GPU normaliser (incrop.NORM_MODE = "torch"); norm_cost = read - read_gpu_norm,
           and max |difference| of the read probabilities and of the splatted ink between the two normalisers
  splat    recto slab written into the crop (IncropBridge.splat)
The first crop is run once before timing (CUDA / cuDNN warm-up). Port of dev/profile_crop.py / dev/profile_real.py to
the entry's predictor.

  python bench/profile_stages.py --weights-dir /root/weights --n 12 --out /out/profile_stages.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ink3d import incrop  # noqa: E402
from ink3d.infer import INCROP_MODES, MIN_FILL, canonical_mode, grid_offset, load_umbilicus  # noqa: E402
from ink3d.volume import Volume, umbilicus_xy_at  # noqa: E402

VOL9_URL = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/"
            "20250821151531-9.366um-1.2m-113keV-masked.zarr")


def crop_list(n, crop=256, step=128):
    bb = json.loads((ROOT / "bench" / "tiles2877_bbox.json").read_text())
    off = grid_offset(crop, step)
    cands = []
    for seg in bb["segments"].values():
        for t in seg["tiles"]:
            c = np.array(t["centre"], np.int64)
            s0 = off + np.round((c - crop // 2 - off) / step).astype(np.int64) * step    # grid crop nearest to the centre
            for d in ((0, 0, 0), (step, 0, 0), (0, step, 0), (0, 0, step)):
                cands.append(tuple(int(v) for v in s0 + np.array(d)))
    seen, out = set(), []
    for k in range(4):                                     # round-robin over tiles: one shift per tile at a time
        for i in range(k, len(cands), 4):
            if cands[i] not in seen:
                seen.add(cands[i]); out.append(cands[i])
    return out[:n]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="/root/weights")
    ap.add_argument("--umbilicus", default=str(ROOT / "bench" / "umb0841.json"))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--modes", default="entry")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = torch.device("cuda")
    modes = [canonical_mode(m) for m in a.modes.split(",")]
    readers = sorted({INCROP_MODES[m]["reader"] for m in modes})
    br = incrop.IncropBridge(a.weights_dir, readers, dev)
    g = incrop.gb()
    vol = Volume(VOL9_URL, 0)
    umb = load_umbilicus(a.umbilicus)
    S = g.SIDE

    def sync():
        torch.cuda.synchronize(); return time.time()

    def run(ct, umb_yx, cfg, rec, norm_check):
        axis = torch.arange(S, device=dev).float()
        to_c = torch.zeros(3, S, S, S, device=dev)
        to_c[1] = (float(umb_yx[0]) - axis)[None, :, None]
        to_c[2] = (float(umb_yx[1]) - axis)[None, None, :]
        t = sync(); band, normal = br.predict_surface(ct, to_c, cfg.get("surface_mode", "w27")); rec["surface"] = sync() - t
        t = sync(); sh = g.split_sheets(band, normal); rec["sheets"] = sync() - t
        if sh is None:
            rec.update(n_sheets=0, read=0.0, read_gpu_norm=0.0, splat=0.0)
            return
        rec["n_sheets"] = int(sh[2].shape[0]); rec["sheet_px"] = int(sh[2].sum())
        syms, ctx = tuple(cfg.get("syms", [0])), int(cfg.get("ctx", 0))
        incrop.NORM_MODE = "cpu"
        t = sync(); pr = br.read_fast(ct, sh, cfg["reader"], syms, ctx=ctx); rec["read"] = sync() - t
        t = sync(); ink, _ = br.splat(pr, sh, cfg.get("slab")); rec["splat"] = sync() - t
        incrop.NORM_MODE = "torch"
        t = sync(); pr2 = br.read_fast(ct, sh, cfg["reader"], syms, ctx=ctx); rec["read_gpu_norm"] = sync() - t
        incrop.NORM_MODE = "cpu"
        if norm_check:
            ink2, _ = br.splat(pr2, sh, cfg.get("slab"))
            m = sh[2]
            rec["gpu_norm_max_abs_diff_prob"] = float((pr - pr2)[m].abs().max()) if m.any() else 0.0
            rec["gpu_norm_mean_abs_diff_prob"] = float((pr - pr2)[m].abs().mean()) if m.any() else 0.0
            rec["gpu_norm_max_abs_diff_ink"] = float((ink - ink2).abs().max())

    crops = crop_list(a.n + 1)
    rows = []
    t_all = time.time()
    for ci, (z0, y0, x0) in enumerate(crops):
        t = time.time(); raw = vol.read(z0, y0, x0, S, S, S); fetch = time.time() - t
        if (raw > 0).mean() < MIN_FILL:
            continue
        ct = torch.from_numpy(raw).to(dev).float()
        u = umbilicus_xy_at(umb, z0 + S / 2)
        umb_yx = torch.tensor([u[0] - y0, u[1] - x0], device=dev, dtype=torch.float32)
        if ci == 0:                                          # warm-up, not timed
            for m in modes:
                run(ct, umb_yx, INCROP_MODES[m], {}, False)
            continue
        for m in modes:
            rec = {"crop": [z0, y0, x0], "mode": m, "fetch": fetch}
            run(ct, umb_yx, INCROP_MODES[m], rec, True)
            rec["total_gpu_stages"] = rec["surface"] + rec["sheets"] + rec["read"] + rec["splat"]
            rows.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    stages = ("fetch", "surface", "sheets", "read", "read_gpu_norm", "splat", "total_gpu_stages")
    summary = {}
    for m in modes:
        r = [x for x in rows if x["mode"] == m]
        if not r:
            continue
        s = {k: round(float(np.mean([x[k] for x in r])), 4) for k in stages}
        s["norm_cost"] = round(s["read"] - s["read_gpu_norm"], 4)
        s["share_of_total"] = {k: round(s[k] / s["total_gpu_stages"], 3) for k in ("surface", "sheets", "read", "splat")}
        s["crops"] = len(r); s["mean_sheets"] = round(float(np.mean([x.get("n_sheets", 0) for x in r])), 2)
        s["gpu_norm_max_abs_diff_prob"] = max(x.get("gpu_norm_max_abs_diff_prob", 0.0) for x in r)
        s["gpu_norm_max_abs_diff_ink"] = max(x.get("gpu_norm_max_abs_diff_ink", 0.0) for x in r)
        summary[m] = s
    res = {"note": __doc__.split("\n\n")[0] + " Seconds per crop (mean over crops).", "gpu": torch.cuda.get_device_name(0),
           "torch": torch.__version__, "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "volume": VOL9_URL,
           "modes": {m: INCROP_MODES[m] for m in modes}, "summary": summary, "crops": rows,
           "wall_s": round(time.time() - t_all, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
