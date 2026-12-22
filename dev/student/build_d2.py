"""D2: in-domain 3D targets from bridge v2 (atlas-mini-h surface + reader ensemble/TTA) on non-reserved crops.

Crops are 256^3. Two ways to place them:
  mesh   - centred (with jitter) on random vertices of public segment meshes of the volume, so most crops hold sheets
           and the ink-bearing regions are well represented;
  random - uniform inside the scroll (crops with < 15% non-zero CT are skipped), for domain coverage.
Every crop passes volume.assert_trainable before it is read. The scroll centre (needed only to tell recto from verso)
comes from --umbilicus (file, zyx points) or is estimated per volume from the crops themselves with atlas normals
(least-squares, mesh-free; incrop_3d_ink.estimate_centre).

Saved per crop (npz, uint8): ct, ink (slab, 0..255), w_ink, recto, sheet (= train.py keys) + band (atlas recto prob).

  python -m dev.student.build_d2 --sample PHerc0814 --volid 20250804134230 --spacing-um 9.362 --out data/d2 --crops 60
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ink3d import tifxyz
from ink3d.tifxyz import S3, s3_list
from ink3d.volume import ReservedRegionError, Volume, assert_trainable, umbilicus_xy_at

from .targets import dense_targets, save_sample

C = 256
EXCLUDE_SEGMENTS = ("w058", "w060", "w062")   # PHerc1447 human-label windings: evaluation only


def mesh_vertices(sample, volid, cache: Path, rng, max_segs=40):
    _, segs = s3_list(f"{sample}/segments/")
    segs = [p for p in segs if not any(e in p for e in EXCLUDE_SEGMENTS)]
    rng.shuffle(segs)
    pts = []
    for p in segs[:max_segs]:
        keys, _ = s3_list(p + "mesh/", None)
        mesh = sorted({k.rsplit("/", 1)[0] for k in keys if f"-on-{volid}" in k and k.endswith("x.tif") and "intermediate" not in k})
        if not mesh:
            continue
        seg = p.rstrip("/").rsplit("/", 1)[-1]
        try:
            d = tifxyz.fetch(f"{S3}/{mesh[0]}", cache / seg / "mesh")
            xyz, _, _ = tifxyz.read(d)
        except Exception as e:  # noqa
            print(json.dumps({"segment": seg, "error": repr(e)[:200]}), flush=True)
            continue
        ok = np.isfinite(xyz).all(-1) & (xyz > 0).all(-1)
        v = xyz[ok][:, ::-1]                     # zyx
        if len(v):
            pts.append((seg, v[rng.choice(len(v), min(len(v), 400), replace=False)]))
    return pts


def recto_mask(sheets):
    pts, nrm, mask = sheets
    rec = torch.zeros(C, C, C, device=pts.device)
    q = torch.round(pts[mask]).long()
    ok = ((q >= 0) & (q < C)).all(-1)
    q = q[ok]
    rec[q[:, 0], q[:, 1], q[:, 2]] = 1
    return rec


def papyrus_prob(ct: torch.Tensor) -> torch.Tensor:
    """Crude occupancy for explicit negatives: blurred CT above a per-crop Otsu threshold (soft)."""
    from ink3d.geom import blur3d
    b = blur3d(ct, 1.0)
    v = b[b > 0].flatten()
    if v.numel() < 1000:
        return torch.zeros_like(ct)
    v = v[torch.randint(0, v.numel(), (200000,), device=v.device)].cpu().numpy()
    hist, edges = np.histogram(v, 128)
    w = np.cumsum(hist); m = np.cumsum(hist * edges[:-1])
    var = (m[-1] * w / w[-1] - m) ** 2 / np.maximum(w * (w[-1] - w), 1)
    thr = float(edges[np.argmax(var)])
    return torch.sigmoid((b - thr) / 6.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--volid", required=True)
    ap.add_argument("--spacing-um", type=float, required=True)
    ap.add_argument("--volume-url", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crops", type=int, default=60)
    ap.add_argument("--mode", default="mesh", choices=["mesh", "random"])
    ap.add_argument("--umbilicus", default="", help="zyx points json; empty = estimate from crops")
    ap.add_argument("--weights-dir", default=str(Path.home() / "weights"))
    ap.add_argument("--readers", default="readerv3,argusv3")
    ap.add_argument("--syms", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--shifts", default="0")
    ap.add_argument("--cache", default=str(Path.home() / "cache_d2"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jitter", type=int, default=48)
    a = ap.parse_args(argv)
    from ink3d.incrop import IncropBridge, gb
    from ink3d.infer import load_umbilicus
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    url = a.volume_url
    if not url:
        _, vols = s3_list(f"{a.sample}/volumes/")
        url = next(f"{S3}/{p.rstrip('/')}" for p in vols if p.split("/")[-2].startswith(a.volid) and p.rstrip("/").endswith("masked.zarr") and "vcd3d" not in p)
    vol = Volume(url, 0)
    D, H, W = vol.shape
    # candidate origins
    cands = []
    if a.mode == "mesh":
        for seg, v in mesh_vertices(a.sample, a.volid, Path(a.cache), rng):
            for p in v:
                cands.append((seg, (p - C // 2 + rng.integers(-a.jitter, a.jitter + 1, 3)).astype(int)))
        rng.shuffle(cands)
    else:
        for _ in range(a.crops * 20):
            cands.append(("random", np.array([rng.integers(0, D - C), rng.integers(0, H - C), rng.integers(0, W - C)])))
    ok = []
    for seg, o in cands:
        bbox = (int(o[0]), int(o[1]), int(o[2]), int(o[0]) + C, int(o[1]) + C, int(o[2]) + C)
        try:
            assert_trainable(vol.url, bbox, 0)
        except ReservedRegionError:
            continue
        ok.append((seg, bbox))
        if len(ok) >= a.crops * 3:
            break
    dev = torch.device("cuda")
    br = IncropBridge(a.weights_dir, a.readers.split(","), dev)
    umb = load_umbilicus(a.umbilicus) if a.umbilicus else None
    if umb is None:
        origins = [b[:3] for _, b in ok[: min(len(ok), 40)]]
        cen = gb().estimate_centre(br.surface_model, lambda o: vol.read(*o, C, C, C), origins)
        print(json.dumps({"centre": cen}), flush=True)
        umb = np.array([[0, *cen["centre_yx"]], [D, *cen["centre_yx"]]], np.float64)
        (out / f"centre_{a.sample}_{a.volid}.json").write_text(json.dumps(cen))
    syms = tuple(int(s) for s in a.syms.split(",")); shifts = tuple(int(s) for s in a.shifts.split(","))
    made, log = 0, []
    for seg, bbox in ok:
        if made >= a.crops:
            break
        name = f"{a.sample}_{a.volid}_{bbox[0]}_{bbox[1]}_{bbox[2]}.npz"
        if (out / name).exists():
            made += 1
            continue
        t0 = time.time()
        raw = vol.read(bbox[0], bbox[1], bbox[2], C, C, C)
        if (raw > 0).mean() < 0.15:
            continue
        ct = torch.from_numpy(raw.astype(np.float32)).to(dev)
        uyx = umbilicus_xy_at(umb, bbox[0] + C / 2)
        sh = br.surface(ct, torch.tensor([uyx[0] - bbox[1], uyx[1] - bbox[2]], device=dev))
        band = br.last_band
        if sh is None:
            ink = torch.zeros_like(ct); wgt = torch.zeros_like(ct); rec = torch.zeros_like(ct)
        else:
            pr = br.read(ct, sh, a.readers.split(","), syms, shifts)
            ink, wgt = br.splat(pr, sh)
            rec = recto_mask(sh)
        smp = dense_targets(ct, ink, wgt, rec, papyrus_prob(ct))
        smp["band"] = np.clip(np.round(band.cpu().numpy() * 255), 0, 255).astype(np.uint8)
        meta = {"sample": a.sample, "volume": vol.url, "volid": a.volid, "segment": seg, "bbox": list(bbox),
                "spacing_um": a.spacing_um, "has_sheet": True, "source": "D2", "mode": a.mode,
                "sheets": 0 if sh is None else int(len(sh[0])), "readers": a.readers, "syms": list(syms), "shifts": list(shifts),
                "centre_yx": [float(uyx[0]), float(uyx[1])], "sec": round(time.time() - t0, 1),
                "charted_frac": float((wgt > 0).float().mean())}
        save_sample(out / name, smp, meta)
        made += 1
        log.append(meta)
        print(json.dumps({k: meta[k] for k in ("bbox", "sheets", "sec", "charted_frac")}), flush=True)
    (out / f"build_{a.sample}_{a.volid}_{a.mode}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
