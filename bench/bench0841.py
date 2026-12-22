"""PHerc0841 held-out benchmark for crop-local 3D ink predictors, with the points, tiles and offsets of villa PR #2877
(https://github.com/ScrollPrize/villa/pull/2877; 9.366 um scan only): strict points of the 2.403 um label canvas
carried to the 9.366 um mesh; the model is read at the point and at offsets along the mesh normal (default -4..+4,
BENCH_OFFSETS=-12,12 for the bleed metric); AUC per segment, mean over 3 segments. The entry's command (env/repro.sh):

  python bench/bench0841.py --bridge incrop --incrop-readers argusv3 --umbilicus bench/umb0841.json \
      --configs bench/cfg_entry.json --blend-stride 128 --segments SEG --out OUT/b2877_0.json

--blend-stride S (the entry's setting, S = 128 = infer.py --step): crops of infer.py's global grid (starts off + k*S,
off = -(crop - S) // 2) that come within max|offset| + 1 voxels of a point, crops with < 2 % non-zero CT skipped as in
infer.py, every sample weighted with infer.py's window (infer.window_at) times the crop's coverage mask and normalised
by the summed weights. This is infer.py --seamless blending with the same crops and the same weights, but a different interpolation order:
the bench samples each crop's output at the point (trilinear, inside the crop) and then blends those samples, while
infer.py blends voxels (each voxel with its own window x coverage mask), rounds to uint8, and bench/score_zarr.py then
interpolates the blended voxels at the point. The orders differ near the edge of a crop's splatted slab: there a
crop's trilinear sample mixes in its zero-weight (unsplatted) voxels and pulls the blended value down, whereas
infer.py drops those voxels per voxel. Measured on #2877 (docs/metrics_2877.json, bench/expect_table.json): point AUC
0.785 bench vs 0.795 infer.py (per segment +0.015, +0.012, +0.004), max4 within 0.0015. --voxel-order additionally
computes the infer.py order exactly (per point the 8 surrounding voxels are blended over crops with infer.py's
per-voxel weights, rounded to uint8 and then interpolated) and reports it as <config>_vox_* keys and v_vox in the npz;
the default keys are unchanged. Without --blend-stride every point is read from one crop whose centre region
(crop - 2 * margin) contains it.

Per config the json row has _point, _bandmax (max over offsets -4..+4), and _metrics (bench/metrics.py: point,
max1/2/4, mean3, far_near_ink); the per-config npz keeps the full profile (v: offsets x points) and the offsets.
The 2D S3 reader maps on the 9.366 um render canvas are scored too ('ref_*': the mesh baselines).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d import tifxyz  # noqa: E402
from ink3d.evaluate import roc_auc  # noqa: E402
from ink3d.geom import sample_points  # noqa: E402
from ink3d.volume import Volume, open_remote_array, read_padded  # noqa: E402
from ink3d.infer import MIN_FILL, crop_starts, window_at  # noqa: E402
from bench.metrics import profile_metrics  # noqa: E402

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841"
VOL24, VOL9 = "20260319124803", "20250821151531"
VOL9_URL = f"{BUCKET}/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr"
SEGMENTS = ("20260220213127-w00", "20260220214732-auto_grown_20260220144552896", "20260221022814-auto_grown_20260220174252405")
LABELS = "ink-labels/2.403um-volume-20260319124803/20260918"
TILE = 104
DEFAULT_TILES = {
    "20260220213127-w00": [[312, 624], [416, 624], [520, 520]],
    "20260220214732-auto_grown_20260220144552896": [[520, 312], [156, 416]],
    "20260221022814-auto_grown_20260220174252405": [[208, 468]],
}
OFFSETS = tuple(range(-4, 5))
if __import__("os").environ.get("BENCH_OFFSETS"):   # e.g. "-12,12": wider profile along the normal (neighbour-sheet bleed)
    _lo, _hi = (int(x) for x in __import__("os").environ["BENCH_OFFSETS"].split(","))
    OFFSETS = tuple(range(_lo, _hi + 1))


def bilinear(g, fy, fx):
    H, W = g.shape[:2]
    y0 = np.floor(fy).astype(np.int64); x0 = np.floor(fx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
    y0 = np.clip(y0, 0, H - 2); x0 = np.clip(x0, 0, W - 2)
    wy = (fy - y0)[..., None]; wx = (fx - x0)[..., None]
    out = g[y0, x0] * (1 - wy) * (1 - wx) + g[y0 + 1, x0] * wy * (1 - wx) + g[y0, x0 + 1] * (1 - wy) * wx + g[y0 + 1, x0 + 1] * wy * wx
    out[~inside] = np.nan
    return out


def segment_points(seg, cache: Path):
    stamp = seg.split("-")[0]
    d24 = tifxyz.fetch(f"{BUCKET}/segments/{seg}/mesh/{stamp}-on-{VOL24}-2.403um.tifxyz", cache / seg / "m24")
    d9 = tifxyz.fetch(f"{BUCKET}/segments/{seg}/mesh/{stamp}-on-{VOL9}-9.366um.tifxyz", cache / seg / "m9")
    xyz24, s24, _ = tifxyz.read(d24); xyz9, s9, _ = tifxyz.read(d9)
    lab = {}
    for k in ("inklabels", "supervision", "validation"):
        f = cache / seg / f"{k}.npy"
        if not f.exists():
            np.save(f, np.asarray(open_remote_array(f"{BUCKET}/segments/{seg}/{LABELS}/{k}.zarr/0")[:]) > 0)
        lab[k] = np.load(f)
    Hc, Wc = lab["inklabels"].shape
    H, W = xyz24.shape[:2]; H9, W9 = xyz9.shape[:2]
    iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    cy = np.clip(np.rint(iy / s24).astype(np.int64), 0, Hc - 1); cx = np.clip(np.rint(ix / s24).astype(np.int64), 0, Wc - 1)
    g9y, g9x = (iy + 0.5) * (H9 / H) - 0.5, (ix + 0.5) * (W9 / W) - 0.5
    c9y = (g9y - H9 / 2) / s9 + round(H9 / s9) / 2 - 0.5
    c9x = (g9x - W9 / 2) / s9 + round(W9 / s9) / 2 - 0.5
    xyz9_on24 = bilinear(xyz9, g9y, g9x)
    defined = np.isfinite(xyz24).all(-1) & np.isfinite(xyz9_on24).all(-1)
    strict = lab["supervision"][cy, cx] & lab["validation"][cy, cx] & defined
    tm = np.zeros_like(strict)
    for y, x in DEFAULT_TILES[seg]:
        tm[y:y + TILE, x:x + TILE] = True
    nrm = tifxyz.normals_xyz(xyz9_on24)
    pts = strict & tm & np.isfinite(nrm).all(-1)
    return {"zyx": xyz9_on24[..., ::-1][pts], "n": nrm[..., ::-1][pts], "ink": lab["inklabels"][cy, cx][pts],
            "render_yx": np.stack([c9y, c9x], -1)[pts], "grid_yx": np.stack([iy, ix], -1)[pts]}


def list_keys(prefix):
    import re
    url = f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/?list-type=2&prefix={prefix}"
    xml = urllib.request.urlopen(url).read().decode()
    return re.findall(r"<Key>([^<]+)</Key>", xml)


def reference_scores(seg, P, cache):
    import tifffile
    out = {}
    for key in list_keys(f"PHerc0841/segments/{seg}/ink-detection/"):
        if VOL9 not in key or not key.endswith(".tif"):
            continue
        name = key.rsplit("/", 1)[-1]
        f = cache / seg / name
        if not f.exists():
            f.write_bytes(urllib.request.urlopen(f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{key}").read())
        ref = tifffile.imread(f).astype(np.float32)
        ry = np.clip(np.rint(P["render_yx"][:, 0]).astype(int), 0, ref.shape[0] - 1)
        rx = np.clip(np.rint(P["render_yx"][:, 1]).astype(int), 0, ref.shape[1] - 1)
        v = ref[ry, rx]
        out["ref_" + name.split(VOL9 + "-")[-1][:40]] = roc_auc(v, P["ink"])
        if "reader-v3" in name:
            P["ref_rv3"] = v   # per-point official 2D map value, for figures
        if "argus-v3" in name:
            P["ref_argus"] = v  # per-point official argus-v3 map value (bench/negative_control.py)
    return out


CORNERS = np.array(list(np.ndindex(2, 2, 2)), np.int64)


def vox_accumulate(ink, wgt, Zs, Ns, org, crop, offsets, num, den, sel):
    """--voxel-order: add this crop's contribution to the 8 voxels around each sample (infer.py's per-voxel blending).
    Zs, Ns: (M, 3) float64 global points and normals of the points sel; num/den: (offsets, points, 8) accumulators."""
    cov = wgt > 0
    for oi, o in enumerate(offsets):
        fl = np.floor(Zs + o * Ns).astype(np.int64)
        for ci, c in enumerate(CORNERS):
            v = fl + c - org
            ok = ((v >= 0) & (v < crop)).all(1)
            if not ok.any():
                continue
            idx = torch.as_tensor(v[ok], device=ink.device)
            val = ink[idx[:, 0], idx[:, 1], idx[:, 2]].float().cpu().numpy()
            w = window_at(v[ok].astype(np.float64), crop) * cov[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy()
            s = sel[ok]
            num[oi, s, ci] += val * w
            den[oi, s, ci] += w


def vox_finish(num, den, Z, N, offsets):
    """Blended voxels -> uint8 rounding as infer.py -> trilinear at the samples as bench/score_zarr.py."""
    vox = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    vox = np.clip(np.round(vox * 255), 0, 255) / 255.0
    out = np.zeros(num.shape[:2])
    for oi, o in enumerate(offsets):
        q = Z + o * N
        t = q - np.floor(q)
        for ci, c in enumerate(CORNERS):
            w = np.prod(np.where(c[None] == 1, t, 1 - t), 1)
            out[oi] += w * vox[oi, :, ci]
    return out


class Cached:
    def __init__(self, prob):
        self.prob = prob

    def __call__(self, ct):
        return self.prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default='[{"name":"s0","recto_shift":0}]')
    ap.add_argument("--teachers", default="readerv3")
    ap.add_argument("--surface", default="m7")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--margin", type=int, default=48)
    ap.add_argument("--cache", default="cache0841")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--max-crops", type=int, default=0)
    ap.add_argument("--segments", nargs="+", default=list(SEGMENTS)[::-1])
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--student", default="", help="score a Track-B student checkpoint instead of the bridge")
    ap.add_argument("--spacing-um", type=float, default=9.366)
    ap.add_argument("--blend-stride", type=int, default=0, help=">0: infer.py's global crop grid with step S and its window blending")
    ap.add_argument("--voxel-order", action="store_true", help="with --blend-stride: also score infer.py's interpolation order "
                    "(blend voxels, uint8, then interpolate) as <config>_vox_* keys")
    ap.add_argument("--points", nargs="*", default=None, help="points npz files (prep1447.py) instead of the #2877 segments")
    ap.add_argument("--volume", default=VOL9_URL)
    ap.add_argument("--bridge", default="incrop", help="incrop (the entry's bridge: atlas surface + reader) | unroll (the abandoned v1 path, dev/student)")
    ap.add_argument("--incrop-readers", default="readerv3")
    ap.add_argument("--umbilicus", default="center", help="center = volume centre axis (crude umbilicus); none = in-crop estimate")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Path(a.cache); cache.mkdir(exist_ok=True)
    import os
    configs = json.loads(open(a.configs).read() if os.path.exists(a.configs) else a.configs)
    student = None
    incrop = None
    if a.bridge == "incrop":
        from ink3d.incrop import IncropBridge
        m7 = None
        if any(c.get("m7_union") for c in configs):
            from ink3d.teachers import HF, M7Surface, find_nnunet_dir, hf_file
            import os as _os
            m7 = M7Surface(find_nnunet_dir(hf_file(HF["m7"][0], None, _os.environ.get("INK3D_CACHE", str(Path(a.weights_dir).resolve())))), dev)
        incrop = IncropBridge(a.weights_dir, a.incrop_readers.split(","), dev, m7=m7)
        base = None
    elif a.student:
        from dev.student.model import StudentPredictor, load_student   # abandoned student path (dev/student)
        sm_ = load_student(a.student, dev)
        band_fn = None
        if sm_.cfg.in_ch == 2:
            from ink3d.incrop import IncropBridge
            _br = IncropBridge(a.weights_dir, (), dev)
            def band_fn(ct, _br=_br):
                import numpy as _np
                from ink3d.incrop import gb as _gb
                S = ct.shape[0]
                return _gb().predict_surface(_br.surface_model, ct, torch.zeros(3, S, S, S, device=dev))[0]
        student = StudentPredictor(sm_, spacing_um=a.spacing_um, band_fn=band_fn)
        configs = [{"name": "student"}]
        base = None
    else:
        from dev.student.unroll import LocalUnroll, UnrollConfig, build_unroll   # abandoned unroll path (dev/student)
        class A: pass
        aa = A(); aa.surface = a.surface; aa.teachers = a.teachers; aa.weights_dir = a.weights_dir; aa.unroll_cfg = ""
        base = build_unroll(aa, dev)
    vol = Volume(a.volume, 0)
    if a.points:
        a.segments = a.points; a.no_ref = True
    l3c_t, l3c_n = {}, {}
    results = {"configs": configs, "teachers": a.teachers, "surface": a.surface, "student": a.student, "segments": {}}
    t0 = time.time()
    for seg in a.segments:
        if a.points:
            _d = np.load(seg); P = {k: _d[k] for k in _d.files}; seg = Path(seg).stem.replace("points_", "")
        else:
            P = segment_points(seg, cache)
        row = {"points": int(len(P["ink"])), "ink_fraction": float(P["ink"].mean())}
        if not a.no_ref:
            row.update(reference_scores(seg, P, cache))
        print(seg, row, flush=True)
        Z = P["zyx"]; N = P["n"]
        vals = {c["name"]: np.full((len(OFFSETS), len(Z)), np.nan, np.float32) for c in configs}
        covw = {c["name"]: np.zeros(len(Z), np.float32) for c in configs}
        crop_id = np.full(len(Z), -1, np.int32)
        inner = a.crop - 2 * a.margin
        lo_all = np.floor(Z.min(0)) - a.margin
        starts = [np.arange(lo_all[i], Z[:, i].max() + 1, inner).astype(int) for i in range(3)]
        blend = a.blend_stride > 0
        if blend:
            S = a.blend_stride
            R = max(abs(o) for o in OFFSETS) + 1     # a crop counts if any sample of a point's profile falls in it
            starts = [crop_starts(int(np.floor(Z[:, i].min() - R)), int(np.ceil(Z[:, i].max() + R)) + 1, a.crop, S, True) for i in range(3)]
            bsum = {c["name"]: np.zeros((len(OFFSETS), len(Z)), np.float64) for c in configs}
            bw = {c["name"]: np.zeros((len(OFFSETS), len(Z)), np.float64) for c in configs}
            bestw = np.zeros(len(Z))
            if a.voxel_order:
                vnum = {c["name"]: np.zeros((len(OFFSETS), len(Z), 8), np.float64) for c in configs}
                vden = {c["name"]: np.zeros((len(OFFSETS), len(Z), 8), np.float64) for c in configs}
        ncrop = 0
        for z0 in starts[0]:
            for y0 in starts[1]:
                for x0 in starts[2]:
                    lo = np.array([z0, y0, x0]) + a.margin
                    sel = np.nonzero((Z >= lo).all(1) & (Z < lo + inner).all(1))[0]
                    if blend:
                        lo = np.array([z0, y0, x0])
                        sel = np.nonzero((Z >= lo - R).all(1) & (Z < lo + a.crop + R).all(1))[0]
                    if sel.size == 0 or (a.max_crops and ncrop >= a.max_crops):
                        continue
                    raw = vol.read(z0, y0, x0, a.crop, a.crop, a.crop)
                    if blend and (raw > 0).mean() < MIN_FILL:     # skipped by infer.py too
                        continue
                    ct = torch.from_numpy(raw).to(dev).float()
                    umb = None
                    if a.umbilicus not in ("center", "none"):
                        from ink3d.infer import load_umbilicus
                        from ink3d.volume import umbilicus_xy_at
                        if not hasattr(a, "_umb"):
                            a._umb = load_umbilicus(a.umbilicus)
                        uyx = umbilicus_xy_at(a._umb, z0 + a.crop / 2)
                        umb = torch.tensor([uyx[0] - y0, uyx[1] - x0], device=dev, dtype=torch.float32)
                    if a.umbilicus == "center":
                        _, Hv, Wv = vol.shape
                        umb = torch.tensor([Hv / 2 - y0, Wv / 2 - x0], device=dev, dtype=torch.float32)
                    p = torch.as_tensor(Z[sel] - np.array([z0, y0, x0]), device=dev, dtype=torch.float32)
                    n = torch.as_tensor(N[sel], device=dev, dtype=torch.float32)
                    prob = base.surface_model(ct).float() if base is not None else None
                    sheets_cache = {}
                    for c in configs:
                        if incrop is not None:
                            mu = float(c.get("m7_union", 0)); smode = c.get("surface_mode", "w27")
                            if (mu, smode) not in sheets_cache:
                                sheets_cache[(mu, smode)] = incrop.surface(ct, umb, mu, smode)
                                sheets_cache[("bn", mu, smode)] = (incrop.last_band, getattr(incrop, "last_normal", None))
                            sh = sheets_cache[(mu, smode)]
                            if c.get("sheets"):   # alternative in-crop sheet extraction on the same band/normal
                                skey = ("l3c", mu, smode, json.dumps(c["sheets"], sort_keys=True))
                                if skey not in sheets_cache:
                                    from ink3d.sheets_multi import build as _l3c_build
                                    bnd, nrm_ = sheets_cache[("bn", mu, smode)]
                                    _t = time.time()
                                    sheets_cache[skey] = _l3c_build(c["sheets"], bnd, nrm_, sh)
                                    l3c_t[c["name"]] = l3c_t.get(c["name"], 0.0) + time.time() - _t
                                    l3c_n[c["name"]] = l3c_n.get(c["name"], 0) + (0 if sheets_cache[skey] is None else len(sheets_cache[skey][0]))
                                sh = sheets_cache[skey]
                            gkey = (mu, smode, c.get("link"), c.get("sigma", 2.0), c.get("refine", 0.0))
                            if (c.get("link") is not None or c.get("sigma", 2.0) != 2.0 or c.get("refine")):
                                if gkey not in sheets_cache:
                                    bnd, nrm_ = sheets_cache[("bn", mu, smode)]
                                    sheets_cache[gkey] = incrop.resplit(bnd, nrm_, c.get("link"), c.get("sigma", 2.0), c.get("refine", 0.0))
                                sh = sheets_cache[gkey]
                            if sh is None:
                                ink = torch.zeros_like(ct); wgt = torch.zeros_like(ct)
                            else:
                                rkey = ("read", id(sh), json.dumps({k: c.get(k) for k in ("fast", "reader", "syms", "ctx", "readers", "shifts", "combine", "norm")}, sort_keys=True))
                                if rkey not in sheets_cache and not c.get("stock"):   # reuse a read across configs that differ only in slab
                                    sheets_cache[rkey] = incrop.read_fast(ct, sh, c.get("reader", "argusv3"), tuple(c.get("syms", [0])), ctx=int(c.get("ctx", 0))) if c.get("fast") else incrop.read(ct, sh, c.get("readers"), tuple(c.get("syms", [0])), tuple(c.get("shifts", [0])), c.get("combine", "mean"), c.get("norm", ""))
                                pr = sheets_cache.get(rkey)
                                if c.get("stock"):   # unmodified Grudgeboy read (reader-v3, its own patching) on the same sheets
                                    if not hasattr(incrop, "_stock_reader"):
                                        from ink3d.incrop import gb, _reader_path
                                        incrop._stock_reader = gb().load_reader(_reader_path("readerv3", Path(a.weights_dir)))
                                    from ink3d.incrop import gb
                                    pr = gb().read_ink(incrop._stock_reader, ct, *sh)
                                ink, wgt = incrop.splat(pr, sh, c.get("slab"), gate=c.get("gate"), ct=ct, gate_tol=c.get("gate_tol", 1.0))
                            covw[c["name"]][sel] = torch.stack([sample_points(wgt, p + o * n) for o in OFFSETS]).max(0).values.cpu().numpy()
                        elif student is not None:
                            ink = student(ct)["ink"]; wgt = torch.ones_like(ink)
                        else:
                            cfg = UnrollConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in c.items() if k != "name"})
                            o_ = LocalUnroll(Cached(prob), base.teachers, cfg, combine=base.combine)(ct, umb)
                            ink = o_["ink"]
                            covw[c["name"]][sel] = torch.stack([sample_points(o_["weight"], p + o * n) for o in OFFSETS]).max(0).values.cpu().numpy()
                        if blend:
                            for oi, o in enumerate(OFFSETS):
                                q = p + o * n
                                qn = q.cpu().numpy().astype(np.float64)
                                inside = ((qn >= 0) & (qn <= a.crop - 1)).all(1)
                                vv = sample_points(ink, q).cpu().numpy()
                                ww = (sample_points(wgt, q).cpu().numpy() > 0) * inside * window_at(qn, a.crop)
                                bsum[c["name"]][oi, sel] += np.nan_to_num(vv) * ww; bw[c["name"]][oi, sel] += ww
                            covw[c["name"]][sel] = np.maximum(covw[c["name"]][sel], (bw[c["name"]][:, sel] > 0).any(0))
                            if a.voxel_order:
                                vox_accumulate(ink, wgt, Z[sel].astype(np.float64), N[sel].astype(np.float64), np.array([z0, y0, x0]),
                                               a.crop, OFFSETS, vnum[c["name"]], vden[c["name"]], sel)
                        else:
                            for oi, o in enumerate(OFFSETS):
                                vals[c["name"]][oi, sel] = sample_points(ink, p + o * n).cpu().numpy()
                    if blend:
                        pn = p.cpu().numpy().astype(np.float64)
                        win0 = window_at(pn, a.crop) * ((pn >= 0) & (pn <= a.crop - 1)).all(1)
                        better = win0 > bestw[sel]; crop_id[sel[better]] = ncrop; bestw[sel[better]] = win0[better]
                    else:
                        crop_id[sel] = ncrop
                    ncrop += 1
                    if ncrop % 10 == 0:
                        print(f"  {seg[:22]} crop {ncrop} {time.time() - t0:.0f}s", flush=True)
                    if a.max_crops and ncrop >= a.max_crops:
                        break
        if blend:
            inside = bestw > 0
            for c in configs:
                vb = np.where(bw[c["name"]] > 0, bsum[c["name"]] / np.maximum(bw[c["name"]], 1e-12), 0.0)
                vals[c["name"]] = np.where(inside[None], vb, np.nan).astype(np.float32)
                if a.voxel_order:
                    vv_ = vox_finish(vnum[c["name"]], vden[c["name"]], Z.astype(np.float64), N.astype(np.float64), OFFSETS)
                    vals[c["name"] + "_vox"] = np.where(inside[None], vv_, np.nan).astype(np.float32)
                    del vnum[c["name"]], vden[c["name"]]
        for c in configs:
            v = vals[c["name"]]
            ok = ~np.isnan(v[OFFSETS.index(0)])
            row[c["name"] + "_point"] = roc_auc(v[OFFSETS.index(0)][ok], P["ink"][ok])
            band = [i for i, o in enumerate(OFFSETS) if abs(o) <= 4]
            row[c["name"] + "_bandmax"] = roc_auc(np.nanmax(v[band][:, ok], 0), P["ink"][ok])
            row[c["name"] + "_metrics"] = profile_metrics(v, P["ink"], np.array(OFFSETS))
            if c["name"] + "_vox" in vals:
                vx = vals[c["name"] + "_vox"]
                row[c["name"] + "_vox_point"] = roc_auc(vx[OFFSETS.index(0)][ok], P["ink"][ok])
                row[c["name"] + "_vox_bandmax"] = roc_auc(np.nanmax(vx[[i for i, o in enumerate(OFFSETS) if abs(o) <= 4]][:, ok], 0), P["ink"][ok])
                row[c["name"] + "_vox_metrics"] = profile_metrics(vx, P["ink"], np.array(OFFSETS))
            row[c["name"] + "_coverage"] = float(ok.mean())
            row[c["name"] + "_per_offset"] = {str(o): roc_auc(v[i][ok], P["ink"][ok]) for i, o in enumerate(OFFSETS)}
            cv = ok & (covw[c["name"]] > 0)
            row[c["name"] + "_charted_frac"] = float(cv.mean())
            row[c["name"] + "_bandmax_charted"] = roc_auc(np.nanmax(v[band][:, cv], 0), P["ink"][cv]) if cv.sum() > 10 else None
            pc = []
            for k in np.unique(crop_id[ok]):
                m = ok & (crop_id == k)
                if m.sum() > 200 and 0 < P["ink"][m].mean() < 1:
                    pc.append(roc_auc(np.nanmax(v[band][:, m], 0), P["ink"][m]))
            row[c["name"] + "_percrop_bandmax_median"] = float(np.median(pc)) if pc else None
            extra = {"v_vox": vals[c["name"] + "_vox"]} if c["name"] + "_vox" in vals else {}
            np.savez_compressed(Path(a.out).with_suffix(f".{seg if a.points else seg[:14]}.{c['name']}.npz"), v=v, offsets=np.array(OFFSETS), cov=covw[c["name"]], crop=crop_id, ink=P["ink"],
                                grid_yx=P["grid_yx"], ref_rv3=P.get("ref_rv3", np.full(len(P["ink"]), np.nan, np.float32)),
                                **({"ref_argus": P["ref_argus"]} if "ref_argus" in P else {}),
                                **({"tile": P["tile"]} if "tile" in P else {}), **extra)
        row["crops"] = ncrop; row["sec"] = round(time.time() - t0, 1)
        row["l3c_sheet_sec"] = dict(l3c_t); row["l3c_sheets"] = dict(l3c_n)
        results["segments"][seg] = row
        print(seg, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in row.items() if "per_offset" not in k}, flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=1, default=float))
    keys = sorted({k for r in results["segments"].values() for k in r if k.endswith(("_point", "_bandmax")) or k.startswith("ref_")})
    results["mean_over_segments"] = {k: float(np.nanmean([r.get(k, np.nan) for r in results["segments"].values()])) for k in keys}
    Path(a.out).write_text(json.dumps(results, indent=1, default=float))
    print("MEAN", {k: round(v, 3) for k, v in results["mean_over_segments"].items()})


if __name__ == "__main__":
    main()