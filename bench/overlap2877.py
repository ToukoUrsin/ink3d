"""#2877 scores without any point that a crop touching an atlas-mini-h-allowed training window could have produced.
The surface model (not the ink reader) saw 645 128^3 windows of this PHerc0841 scan; a 256^3 crop containing a point p can
touch a window at low only if low - 256 < p < low + 128 + 256 on every axis, so those points are dropped (superset).
Ours = max over the offsets --offsets LO HI (default -4 4: the +-4 band max of the headline) of the bench npz profile
(env/repro.sh writes offsets -12..12; only the rows LO..HI are used); point = offset 0. Means: unweighted over the 3
segments (as the headline) and weighted by points (all: every scored point; kept: the kept points).
  python bench/overlap2877.py OUT_DIR WINDOWS_JSON [--cache OUT_DIR/cache0841] [--name entry] [--offsets -4 4] [--json OUT_DIR/overlap2877.json]
(--name = the bench0841 config; default entry = the entry, infer.py --mode entry)"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.bench0841 import SEGMENTS, VOL9, segment_points, list_keys
from ink3d.evaluate import roc_auc

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("windows"); ap.add_argument("--cache", default=None); ap.add_argument("--name", default="entry")
ap.add_argument("--offsets", type=int, nargs=2, default=[-4, 4], metavar=("LO", "HI")); ap.add_argument("--json", default=None)
a = ap.parse_args(); out = Path(a.out); cache = Path(a.cache or out / "cache0841"); lo_o, hi_o = a.offsets
low = np.array([w["low"][::-1] for w in json.load(open(a.windows)) if VOL9 in w["scan"]], np.float64)
print("windows on this scan:", len(low))
res = {}
for seg in SEGMENTS:
    f = glob.glob(str(out / f"*.{seg[:14]}.{a.name}.npz"))[0]; d = np.load(f)
    P = segment_points(seg, cache); Z = P["zyx"]
    assert len(Z) == len(d["ink"]) and (P["ink"] == d["ink"]).all()
    near = np.zeros(len(Z), bool)
    for i in range(0, len(Z), 4096):
        z = Z[i:i + 4096, None, :]
        near[i:i + 4096] = ((z > low[None] - 256) & (z < low[None] + 128 + 256)).all(-1).any(-1)
    O = np.asarray(d["offsets"]) if "offsets" in d.files else np.arange(len(d["v"])) - (len(d["v"]) - 1) // 2
    sel = (O >= lo_o) & (O <= hi_o)
    assert sel.sum() == hi_o - lo_o + 1, f"offsets {lo_o}..{hi_o} not all in the npz ({O.min()}..{O.max()})"
    V = d["v"][sel]
    keep = ~near; ours = np.nanmax(np.where(np.isnan(V), -np.inf, V), 0); ours[~np.isfinite(ours)] = np.nan; ok = keep & np.isfinite(ours)
    pt = d["v"][list(O).index(0)]; okp = keep & np.isfinite(pt)
    row = {"points": int(len(Z)), "kept": int(ok.sum()), "scored": int(np.isfinite(ours).sum()),
           "ours_all": roc_auc(ours[np.isfinite(ours)], P["ink"][np.isfinite(ours)]), "ours_kept": roc_auc(ours[ok], P["ink"][ok]),
           "ours_point_all": roc_auc(pt[np.isfinite(pt)], P["ink"][np.isfinite(pt)]), "ours_point_kept": roc_auc(pt[okp], P["ink"][okp])}
    import tifffile
    for key in list_keys(f"PHerc0841/segments/{seg}/ink-detection/"):
        if VOL9 not in key or not key.endswith(".tif") or not ("reader-v3" in key or "argus-v3" in key): continue
        name = key.rsplit("/", 1)[-1]; tf = cache / seg / name
        if not tf.exists():
            import urllib.request; tf.write_bytes(urllib.request.urlopen(f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{key}").read())
        ref = tifffile.imread(tf).astype(np.float32)
        ry = np.clip(np.rint(P["render_yx"][:, 0]).astype(int), 0, ref.shape[0] - 1); rx = np.clip(np.rint(P["render_yx"][:, 1]).astype(int), 0, ref.shape[1] - 1)
        v = ref[ry, rx]; tag = "argus" if "argus" in name else "rv3"
        row[f"mesh_{tag}_all"] = roc_auc(v, P["ink"]); row[f"mesh_{tag}_kept"] = roc_auc(v[ok], P["ink"][ok])
    res[seg] = row; print(seg, {k: round(x, 3) if isinstance(x, float) else x for k, x in row.items()}, flush=True)
segs = [s for s in res]
keys = [k for k in res[segs[0]] if k not in ("points", "kept", "scored")]
res["mean"] = {k: float(np.mean([res[s][k] for s in segs])) for k in keys}
res["mean_pointweighted"] = {k: float(np.average([res[s][k] for s in segs], weights=[res[s]["kept" if k.endswith("_kept") else "scored"] for s in segs]))
                             for k in keys}
res["offsets"] = [lo_o, hi_o]
res["note"] = (f"ours = max over offsets {lo_o}..{hi_o} of the bench npz profile (bench/bench0841.py, config {a.name}); ours_point = offset 0; "
               "_all = every scored point, _kept = without the points near an atlas-mini-h training window (superset rule); "
               "mesh_* = the official 2D maps on the organisers' mesh at the same points. mean = unweighted over the 3 segments; "
               "mean_pointweighted = weighted by scored points (_all) or kept points (_kept).")
print("MEAN", {k: round(v, 3) for k, v in res["mean"].items()})
print("MEAN (point-weighted)", {k: round(v, 3) for k, v in res["mean_pointweighted"].items()})
Path(a.json or out / "overlap2877.json").write_text(json.dumps(res, indent=1))
