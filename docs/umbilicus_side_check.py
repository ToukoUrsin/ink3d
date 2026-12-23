"""Which side of the sheets do the umbilicus files call the recto? A check without ink labels, run on a GPU in the image.

  python docs/umbilicus_side_check.py OUT.json [--scrolls PHerc0191,...] [--windows 400] [--calib DIR_WITH_1447_POINTS]
                                      [--controls PHerc0125,PHerc0211,...] [--seed 0]

The allowed surface model (atlas-mini-h-allowed) marks the recto FACE of a sheet, so the papyrus body lies behind that band, on
the side away from the scroll centre. In random 128^3 windows of the reserved third (chunk-aligned, uniform over windows with at
least half non-zero CT, --seed 0 unless stated, z inside the hand-made file's range), at up to 4,000 voxels with band > 0.5 per window: is the mean
CT 1..6 voxels behind the band (away from the axis) higher than 1..6 voxels in front of it? score = share of voxels where it is;
an axis on the wrong side scores 1 - score. Only the sign of the model's normal is taken from the axis, as in infer.py.
"disagree" = the voxels where the hand-made and the estimated (core) axis call different sides: which one has the body behind?
Calibration where human-labelled meshes give the side: PHerc1447 z 11.7k-14.4k (points of bench/prep1447.py) and PHerc0841 #2877.
Controls: the same uniform windows in scrolls with an official file, z below the reserved third, side from the official file: what
a good axis scores when the windows cover the whole section and not only the outer sheets people have labelled.
"_raw_normal" = share of voxels where the model's own unflipped normal points to the axis: near 0.5 over whole sections, so the
model's sign says nothing about the side. 95 % intervals: bootstrap over windows.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ink3d.incrop import gb  # noqa: E402
from ink3d.infer import load_umbilicus  # noqa: E402
from ink3d.volume import Volume, umbilicus_xy_at  # noqa: E402

SIX = "PHerc0191,PHerc0257,PHerc0268,PHerc1218,PHerc1447,PHerc1545"
C = 128


def window_stats(model, raw, origin, axes, rng):
    """Per window: n voxels, and per axis the count with the papyrus body behind the band; None when there is no band."""
    x = torch.from_numpy(raw[None]).cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        band, normal = model(x)
    band = band[0, 0].float().sigmoid()
    nrm = torch.nn.functional.normalize(normal[0].float().flip(0), dim=0)          # xyz -> zyx
    p = torch.nonzero(band[8:-8, 8:-8, 8:-8] > 0.5) + 8
    if len(p) < 500:
        return None
    p = p[torch.from_numpy(rng.permutation(len(p))[:4000]).cuda()]
    n = nrm[:, p[:, 0], p[:, 1], p[:, 2]].T
    ct = x[0].float()

    def mean_ct(side):                                              # mean CT at p + side * (1..6) * n
        q = torch.stack([p.float() + side * k * n for k in range(1, 7)])                        # (6, N, 3)
        g = (q / (C - 1) * 2 - 1).flip(-1)[None, None]
        return torch.nn.functional.grid_sample(ct[None, None], g, align_corners=True)[0, 0, 0].mean(0)
    b = torch.sign(mean_ct(-1) - mean_ct(1)).cpu().numpy()          # +1: body on the -n side, so the recto faces +n
    zyx = p.cpu().numpy() + np.asarray(origin)
    nn = n.cpu().numpy()
    row = {"n": len(p), "origin": [int(v) for v in origin]}
    side = {}
    for name, u in axes.items():
        c = umbilicus_xy_at(u, origin[0] + C / 2)
        s = np.sign(((c - zyx[:, 1:]) * nn[:, 1:]).sum(1)); side[name] = s
        row[name] = int((s == b).sum()); row[name + "_raw"] = int((s > 0).sum())
    if "core" in side:
        d = side["hand"] != side["core"]
        row["dis"] = int(d.sum()); row["dis_hand"] = int((side["hand"] == b)[d].sum())
    return row


def summary(rows, axes):
    rng = np.random.default_rng(0)
    out = {"windows": len(rows), "voxels": sum(r["n"] for r in rows)}
    idx = rng.integers(0, len(rows), (2000, len(rows)))

    def ratio(a, b):
        a, b = np.array([r[a] for r in rows], float), np.array([r[b] for r in rows], float)
        if b.sum() == 0:
            return None
        bs = a[idx].sum(1) / np.maximum(b[idx].sum(1), 1)
        return [round(float(a.sum() / b.sum()), 4), *np.round(np.percentile(bs, [2.5, 97.5]), 4).tolist()]
    for a in axes:
        out[a] = ratio(a, "n"); out[a + "_raw_normal"] = ratio(a + "_raw", "n")
    if "core" in axes:
        out["disagree_share"] = ratio("dis", "n"); out["disagree_hand_right"] = ratio("dis_hand", "dis")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--scrolls", default=SIX); ap.add_argument("--windows", type=int, default=400)
    ap.add_argument("--calib", default=""); ap.add_argument("--controls", default=""); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--weights-dir", default="/root/weights")
    a = ap.parse_args()
    w = Path(a.weights_dir)
    model = gb().load_surface_model(w / "atlas-mini-h.safetensors", w / "dinovol_teacher_backbone.pt")
    man = json.loads((ROOT / "data" / "reserved_manifest.json").read_text())["scrolls"]
    umb = lambda d, s: load_umbilicus(str(ROOT / "data" / "umb" / d / f"{s}.json"))  # noqa: E731
    res = {"note": __doc__, "calibration": {}, "controls": {}, "reserved": {}, "windows": {}}

    def run(key, vol, axes, origins, want, rng):
        rows = []
        with ThreadPoolExecutor(16) as ex:
            for i in range(0, len(origins), 32):
                part = origins[i:i + 32]
                for o, raw in zip(part, ex.map(lambda o: vol.read(*o, C, C, C), part)):
                    if (raw > 0).mean() < 0.5 or len(rows) >= want:
                        continue
                    r = window_stats(model, raw.astype(np.uint8), o, axes, rng)
                    if r:
                        rows.append(r)
                if len(rows) >= want:
                    break
        s = summary(rows, axes)
        print(key, json.dumps(s), flush=True)
        res["windows"][key] = rows
        return s
    if a.calib:
        rng = np.random.default_rng(0)
        z = np.concatenate([np.load(f)["zyx"] for f in sorted(Path(a.calib).glob("points_w0*.npz"))])
        o = np.unique((z // C * C).astype(int), axis=0); rng.shuffle(o)
        res["calibration"]["PHerc1447_labelled"] = run("PHerc1447_labelled", Volume(man["PHerc1447"]["volume"], 0), {
            "hand": umb("handmade", "PHerc1447"), "core": umb("estimated_core", "PHerc1447"), "legacy": umb("estimated", "PHerc1447")},
            o.tolist(), a.windows, rng)
        bb = json.loads((ROOT / "bench" / "tiles2877_bbox.json").read_text())
        o = []
        for s in bb["segments"].values():
            b = [v // C * C for v in s["bbox"]]
            o += [[z, y, x] for z in range(b[0], b[3], C) for y in range(b[1], b[4], C) for x in range(b[2], b[5], C)]
        rng.shuffle(o)
        res["calibration"]["PHerc0841"] = run("PHerc0841", Volume(bb["volume"], 0),
                                              {"hand": load_umbilicus(str(ROOT / "bench" / "umb0841.json"))}, o, a.windows, rng)

    def uniform(r, lo, hi, rng):
        zs = np.arange(-(-int(lo) // C) * C, hi - C, C).astype(int)
        return [[int(rng.choice(zs)), int(rng.integers(0, r["shape_zyx"][1] // C)) * C, int(rng.integers(0, r["shape_zyx"][2] // C)) * C]
                for _ in range(a.windows * 20)]
    for s in [x for x in a.controls.split(",") if x]:
        rng = np.random.default_rng(0); r = man[s]; h = umb("official", s)
        o = uniform(r, h[:, 0].min(), r["z_reserved_exact"], rng)
        res["controls"][s] = run(s + "_below_reserved", Volume(r["volume"], 0), {"official": h}, o, a.windows, rng)
    for s in [x for x in a.scrolls.split(",") if x]:
        rng = np.random.default_rng(a.seed)
        r = man[s]; h = umb("handmade", s)
        o = uniform(r, r["z_reserved_exact"], min(h[:, 0].max(), r["shape_zyx"][0]), rng)
        res["reserved"][s] = run(s, Volume(r["volume"], 0), {"hand": h, "core": umb("estimated_core", s), "legacy": umb("estimated", s)},
                                 o, a.windows, rng)
        Path(a.out).write_text(json.dumps(res) + "\n")
    Path(a.out).write_text(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
