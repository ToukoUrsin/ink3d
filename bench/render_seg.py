"""Render the 3D bridge output on a public segment's mesh (development check: does the mesh-free output show letters?).

  python bench/render_seg.py --sample PHerc0211 --volid 20250821151803 --um 9.362 --segment 20261028201525-crop1711-lines123-v9 \
      --window 0 1720 3500 6000 --ds 2 --umbilicus umb.json --out ~/runs/r0211 [--config '{"fast":true,"reader":"argusv3"}']
Writes out/bridge_max.png (max over --offsets), bridge_mean.png, bridge_point.png (offset 0, on the mesh), mesh_rv3.png
(S3 2D map, same canvas pixels), column_point.png and column_max.png (official 2D map | ours, side by side on the same
canvas, each panel contrast-stretched to its 1st..99.5th percentile), stats.json. --mode takes an infer.py mode (e.g.
quality: its reader, TTA, surface mode and recto slab) instead of --config. Crops: a 256^3 grid at --stride, each crop's
output sampled at the mesh points inside it (8-voxel margin) and blended with a sin^2 window (not infer.py's global
grid; a visual check). Mesh is used only to choose crops and sample the saved 3D output, never inside the predictor.
--from-zarr OUT.zarr: do not run the predictor; sample an existing infer.py output (OME-Zarr group, "ink" and
"coverage") at the mesh points instead (trilinear, offsets along the mesh normal) and write column_infer.png: official
reader-v3 map | ours on the mesh (offset 0) | ours max over --offsets, on one canvas with a caption inside the image.
Canvas pixels whose nearest voxel has coverage 0 (no crop found a sheet there) at every sampled offset are shown black.
--dump-points PTS.npz: write the canvas points (zyx, n) of the --ds grid and PTS.json with their bbox +- --margin
rounded outward to multiples of 128 (for infer.py --bbox / --near-points), then exit.
PRIVATE outputs: never publish reserved/eligible images.
"""
import argparse, json, sys, time, urllib.request
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d import tifxyz
from ink3d.geom import sample_points
from ink3d.infer import ENTRY_MODE, INCROP_MODES, canonical_mode, load_umbilicus
from ink3d.volume import Volume, umbilicus_xy_at
from ink3d.tifxyz import s3_list, canvas_to_grid, _bilinear, S3

ap = argparse.ArgumentParser()
ap.add_argument("--sample"); ap.add_argument("--volid"); ap.add_argument("--um", type=float); ap.add_argument("--segment")
ap.add_argument("--window", type=int, nargs=4, default=None, help="canvas r0 r1 c0 c1")
ap.add_argument("--ds", type=int, default=2); ap.add_argument("--stride", type=int, default=192)
ap.add_argument("--umbilicus", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--config", default=json.dumps(INCROP_MODES[ENTRY_MODE])); ap.add_argument("--weights-dir", default=str(Path.home() / "weights"))
ap.add_argument("--mode", default="", help="infer.py mode (entry = the entry; alt_argus, alt_argus_fast, ...: argus-v3 alternatives; old names accepted); overrides --config")
ap.add_argument("--offsets", default="-3,3")
ap.add_argument("--local-mesh", default=None, help="local tifxyz dir instead of an S3 segment (e.g. our own graph patch)")
ap.add_argument("--local-ref", default=None, help="local 2D reference map on the same canvas (e.g. breadth reader-v3-tta.tif)")
ap.add_argument("--from-zarr", default=None, help="sample this infer.py output instead of running the predictor")
ap.add_argument("--dump-points", default=None, help="write the canvas points to this npz (+ .json bbox) and exit")
ap.add_argument("--margin", type=int, default=16, help="--dump-points: bbox margin in voxels")
ap.add_argument("--caption", default="", help="extra caption line for column_infer.png")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
cache = Path.home() / "cache_render" / a.segment; cache.mkdir(parents=True, exist_ok=True)
stamp = a.segment.split("-")[0]
if a.local_mesh:
    xyz, s, _ = tifxyz.read(a.local_mesh)
else:
    keys, _ = s3_list(f"{a.sample}/segments/{a.segment}/mesh/", None)
    mesh = sorted({k.rsplit("/", 1)[0] for k in keys if f"-on-{a.volid}" in k and k.endswith("x.tif") and "intermediate" not in k})[0]
    xyz, s, _ = tifxyz.read(tifxyz.fetch(f"{S3}/{mesh}", cache / "mesh"))
H, W = xyz.shape[:2]; Hc, Wc = round(H / s), round(W / s)
r0, r1, c0, c1 = a.window or (0, Hc, 0, Wc)
yy, xx = np.meshgrid(np.arange(r0, r1, a.ds), np.arange(c0, c1, a.ds), indexing="ij")
P = _bilinear(xyz, canvas_to_grid(yy, H, s), canvas_to_grid(xx, W, s))[..., ::-1]       # zyx
N = _bilinear(tifxyz.normals_xyz(xyz), canvas_to_grid(yy, H, s), canvas_to_grid(xx, W, s))[..., ::-1]
N = N / np.linalg.norm(N, axis=-1, keepdims=True)
ok = np.isfinite(P).all(-1) & np.isfinite(N).all(-1)
Z, NN = P[ok], N[ok]
umb = load_umbilicus(a.umbilicus)
uy = np.array([umbilicus_xy_at(umb, z) for z in Z[:, 0]])
rad = np.stack([np.zeros(len(Z)), uy[:, 0] - Z[:, 1], uy[:, 1] - Z[:, 2]], 1)
NN = NN * np.sign((NN * rad).sum()) # one global sign: recto towards the axis (scoring only)
if a.dump_points:
    lo_ = np.floor(Z.min(0) - a.margin).astype(int) // 128 * 128
    hi_ = -(-np.ceil(Z.max(0) + a.margin + 1).astype(int) // 128) * 128
    np.savez_compressed(a.dump_points, zyx=Z.astype(np.float64), n=NN.astype(np.float32))
    info = {"segment": a.segment, "ds": a.ds, "points": int(len(Z)), "margin": a.margin, "bbox": [*lo_.tolist(), *hi_.tolist()],
            "note": "bbox [z0, y0, x0, z1, y1, x1) of the canvas points +- margin, rounded outward to multiples of 128"}
    Path(a.dump_points).with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info)); sys.exit(0)
o0, o1 = (int(v) for v in a.offsets.split(","))
OFF = list(range(o0, o1 + 1))
a.mode = canonical_mode(a.mode) if a.mode else a.mode
cfg = dict(INCROP_MODES[a.mode]) if a.mode else json.loads(a.config)
t0 = time.time(); n = 0; stime = []
if a.from_zarr:
    from bench.score_zarr import sample_profile
    from ink3d.infer import open_output
    ink_z, cov_z, zattrs = open_output(a.from_zarr)
    zinfo = zattrs.get("ink3d", {})
    cfg = {"from_zarr": a.from_zarr, **{k: zinfo.get(k) for k in ("mode", "seamless", "single_pass", "crop", "step", "spacing_um", "entry")}}
    val = sample_profile(ink_z, Z, NN, OFF)                                  # (offsets, points), trilinear, /255
    if cov_z is not None:                                                    # nearest voxel's coverage per offset
        covp = np.stack([sample_profile(cov_z, np.rint(Z + o * NN), np.zeros_like(Z), [0])[0] > 0 for o in OFF])
        val = np.where(covp, val, np.nan)
    print(f"sampled {len(Z)} points x {len(OFF)} offsets from {a.from_zarr} in {time.time() - t0:.0f}s", flush=True)
else:
    from ink3d.incrop import IncropBridge
    vids = [p for p in s3_list(f"{a.sample}/volumes/")[1] if p.split("/")[-2].startswith(a.volid) and p.rstrip("/").endswith("masked.zarr")]
    vol = Volume(f"{S3}/{vids[0].rstrip('/')}", 0)
    dev = torch.device("cuda")
    br = IncropBridge(a.weights_dir, (cfg.get("reader", "argusv3"),) if cfg.get("fast") else tuple(cfg.get("readers", ["readerv3", "argusv3"])), dev)
    acc = np.zeros((len(OFF), len(Z))); wac = np.zeros((len(OFF), len(Z)))
    C = 256; S = a.stride
    lo = np.floor(Z.min(0)) - C // 2; hi = Z.max(0)
    starts = [np.arange(lo[i], hi[i] + 1, S).astype(int) for i in range(3)]
for z0 in ([] if a.from_zarr else starts[0]):
    for y0 in starts[1]:
        for x0 in starts[2]:
            org = np.array([z0, y0, x0])
            sel = np.nonzero(((Z - org) >= 8).all(1) & ((Z - org) < C - 8).all(1))[0]
            if sel.size < 50:
                continue
            tc = time.time()
            ct = torch.from_numpy(vol.read(z0, y0, x0, C, C, C)).to(dev).float()
            u = umbilicus_xy_at(umb, z0 + C / 2)
            sh = br.surface(ct, torch.tensor([u[0] - y0, u[1] - x0], device=dev), 0.0, cfg.get("surface_mode", "w27"))
            if sh is None:
                continue
            if cfg.get("refine"):
                sh = br.resplit(br.last_band, br.last_normal, None, 2.0, cfg["refine"])
            pr = br.read_fast(ct, sh, cfg.get("reader", "argusv3"), tuple(cfg.get("syms", [0])), ctx=int(cfg.get("ctx", 0))) if cfg.get("fast") else \
                br.read(ct, sh, cfg.get("readers"), tuple(cfg.get("syms", [0])), tuple(cfg.get("shifts", [0])))
            ink, wgt = br.splat(pr, sh, cfg.get("slab"), gate=cfg.get("gate"), ct=ct, gate_tol=cfg.get("gate_tol", 1.0))
            p = torch.as_tensor(Z[sel] - org, device=dev, dtype=torch.float32); nn_ = torch.as_tensor(NN[sel], device=dev, dtype=torch.float32)
            win = np.prod(np.sin(np.pi * (Z[sel] - org + 0.5) / C) ** 2, 1)
            for i, o in enumerate(OFF):
                q = p + o * nn_
                v = sample_points(ink, q).cpu().numpy(); w = (sample_points(wgt, q).cpu().numpy() > 0) * win
                acc[i, sel] += v * w; wac[i, sel] += w
            n += 1; stime.append(time.time() - tc)
            if n % 20 == 0:
                print(f"crop {n} {time.time()-t0:.0f}s {np.mean(stime):.1f}s/crop", flush=True)
if not a.from_zarr:
    val = np.where(wac > 0, acc / np.maximum(wac, 1e-9), np.nan)
vmax = np.nanmax(np.where(np.isnan(val), -1, val), 0); vmax[vmax < 0] = np.nan
vmean = np.nanmean(val, 0)
img = lambda v: np.where(ok, 0.0, np.nan).__setitem__(ok, v) if False else v
def to_img(v):
    im = np.full(ok.shape, np.nan, np.float32); im[ok] = v; return im
bmax, bmean = to_img(vmax), to_img(vmean)
bpoint = to_img(val[OFF.index(0)]) if 0 in OFF else None
from PIL import Image
def save(im, f):
    v = im[np.isfinite(im)]
    lo_, hi_ = (np.percentile(v, [1, 99.5]) if v.size else (0, 1))
    Image.fromarray((np.clip((np.nan_to_num(im, nan=lo_) - lo_) / max(hi_ - lo_, 1e-6), 0, 1) * 255).astype(np.uint8)).save(out / f)
def stretch(im):
    v = im[np.isfinite(im)]
    lo_, hi_ = (np.percentile(v, [1, 99.5]) if v.size else (0, 1))
    return (np.clip((np.nan_to_num(im, nan=lo_) - lo_) / max(hi_ - lo_, 1e-6), 0, 1) * 255).astype(np.uint8)


def compose(panels, f, gap=16, band=40, caption=()):
    """Side-by-side panels [(image, title)] on one canvas with a title band and optional caption lines below."""
    from PIL import ImageDraw, ImageFont
    h, w = panels[0][0].shape
    fs = max(14, w // 70)
    try:
        font = ImageFont.load_default(size=fs)
    except TypeError:                                   # Pillow < 10.1
        font = ImageFont.load_default()
    band = max(band, fs + 16)
    cap_h = (len(caption) * (fs + 8) + 16) if caption else 0
    canvas = Image.new("L", (len(panels) * w + (len(panels) - 1) * gap, h + band + cap_h), 40)
    dr = ImageDraw.Draw(canvas)
    for i, (im, title) in enumerate(panels):
        canvas.paste(Image.fromarray(stretch(im)), (i * (w + gap), band))
        dr.text((i * (w + gap) + 8, 6), title, fill=230, font=font)
    for j, line in enumerate(caption):
        dr.text((8, h + band + 8 + j * (fs + 8)), line, fill=230, font=font)
    canvas.save(out / f)


save(bmax, "bridge_max.png"); save(bmean, "bridge_mean.png")
if bpoint is not None:
    save(bpoint, "bridge_point.png")
np.savez_compressed(out / "render.npz", bmax=bmax, bmean=bmean, ok=ok, **({"bpoint": bpoint} if bpoint is not None else {}))
stats = {"z_range": [float(Z[:, 0].min()), float(Z[:, 0].max())], "crops": n, "sec_per_crop": float(np.mean(stime)) if stime else None, "points": int(ok.sum()), "covered": float(np.isfinite(vmax).mean()), "config": cfg}
mk = [] if a.local_mesh else [k for k in s3_list(f"{a.sample}/segments/{a.segment}/ink-detection/", None)[0] if a.volid in k and "reader-v3" in k and k.endswith(".tif") and "downsampled" not in k]
if mk or a.local_ref:
    import tifffile
    if a.local_ref:
        rf = tifffile.imread(a.local_ref).astype(np.float32)
        if rf.shape != (Hc, Wc):
            rf = np.asarray(Image.fromarray(rf).resize((Wc, Hc), Image.BILINEAR))
        ref = rf[r0:r1:a.ds, c0:c1:a.ds][:ok.shape[0], :ok.shape[1]]
    else:
        f = cache / "rv3.tif"
        if not f.exists():
            f.write_bytes(urllib.request.urlopen(f"{S3}/{mk[0]}").read())
        ref = tifffile.imread(f).astype(np.float32)[r0:r1:a.ds, c0:c1:a.ds][:ok.shape[0], :ok.shape[1]]
    save(np.where(ok, ref, np.nan), "mesh_rv3.png")
    title = f"{a.sample} {a.segment}"
    compose([(np.where(ok, ref, np.nan), f"official reader-v3 2D map on the mesh ({title})"),
             (bmax, f"ours, mesh-free 3D ({a.mode or 'config'}), max over offsets {o0}..{o1} along the mesh normal")], "column_max.png")
    if bpoint is not None and not a.from_zarr:
        compose([(np.where(ok, ref, np.nan), f"official reader-v3 2D map on the mesh ({title})"),
                 (bpoint, f"ours, mesh-free 3D ({a.mode or 'config'}), value on the mesh (offset 0)")], "column_point.png")
    if a.from_zarr and bpoint is not None:
        md = canonical_mode(cfg.get("mode")) or "?"
        sched = " --seamless" + (" (single pass)" if cfg.get("single_pass") else "") if cfg.get("seamless") else ""
        cap = [f"{a.sample} segment {a.segment} (#2877 labelled segment; an in-sample segment: the entry's settings were chosen "
               f"on #2877), {a.um} um scan, whole segment, 1 image px = {a.ds} canvas px of the official render. Same canvas "
               "and same pixels in all three panels.",
               "Left: the official reader-v3 2D ink map (S3 ink-detection) on the hand-made mesh; it needs the mesh.",
               f"Middle: ours = ink3d infer.py --mode {md}{sched} output (OME-Zarr array 'ink', "
               "mesh-free: no mesh at inference), sampled trilinearly at the mesh point (offset 0).",
               f"Right: the same zarr, max over offsets {o0}..{o1} voxels along the mesh normal. The mesh is used only to "
               "sample the 3D output for display.",
               "Each panel is contrast-stretched to its own 1st..99.5th percentile. Black inside the outline: no crop found a "
               "sheet there (coverage 0 at every sampled offset)."] + ([a.caption] if a.caption else [])
        compose([(np.where(ok, ref, np.nan), "official reader-v3 2D map on the mesh"),
                 (bpoint, f"ours (infer.py --mode {md}), on the mesh (offset 0)"),
                 (bmax, f"ours (infer.py --mode {md}), max over {o0}..{o1} along the normal")], "column_infer.png", caption=cap)
    m = ok & np.isfinite(bmax)
    if m.sum() < 10:
        print("too few covered pixels for statistics"); (out / "stats.json").write_text(json.dumps(stats, indent=1)); sys.exit(0)
    rv = ref[m]; lab = rv > np.percentile(rv, 85)
    from ink3d.evaluate import roc_auc
    if bpoint is not None:
        mp = ok & np.isfinite(bpoint)
        stats.update(pearson_point=float(np.corrcoef(ref[mp], bpoint[mp])[0, 1]))
    stats.update(pearson_max=float(np.corrcoef(rv, bmax[m])[0, 1]), pearson_mean=float(np.corrcoef(rv, np.nan_to_num(bmean[m]))[0, 1]),
                 auc_vs_mesh_top15_max=float(roc_auc(bmax[m], lab)), auc_vs_mesh_top15_mean=float(roc_auc(np.nan_to_num(bmean[m]), lab)))
(out / "stats.json").write_text(json.dumps(stats, indent=1))
print("DONE", stats)
