"""Negative control on #2877: how often does the entry call ink on labelled NON-ink papyrus, compared with the official
2D maps at the same points?

  python bench/negative_control.py OUT_DIR [--config entry] [--cache OUT_DIR/cache0841] [--out docs/negative_control.json]

Reads OUT_DIR/b2877_*.<seg>.<config>.npz (bench0841.py, offsets -12..12, blended as infer.py --seamless: the entry's
predictions at every #2877 label point, with the official reader-v3 map value per point (ref_rv3) and, from this code
version on, argus-v3 (ref_argus)) and, when present, OUT_DIR/infer2877.<segment>.npz (bench/score_zarr.py profiles of
infer.py's own output zarr at the same points). When ref_argus is missing it is read from the S3 map tif in --cache at
the points' render coordinates, exactly as bench0841.reference_scores does.

Labelled points are the strict #2877 points (supervision & validation masks); "blank" = labelled, no ink. For every
score (ours on the mesh = offset 0; ours +-4 = max over offsets -4..+4 along the mesh normal; the official reader-v3 and
argus-v3 2D maps on the hand-made mesh) and each recall R in (0.8, 0.9): the threshold that keeps R of the ink points,
and the false-positive rate = fraction of blank points at or above it. For ours also: the fraction of blank points
with predicted ink > 0.5, and of all points with ink > 0.5 at 8..12 voxels off the sheet (|offset| 8..12: neighbouring
sheets or air, where nothing on this sheet should be read). Per segment and pooled over the 3 segments.
Uncovered samples (no crop, NaN in the bench profile) count as 0, as infer.py writes them.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d.evaluate import roc_auc  # noqa: E402

RECALLS = (0.8, 0.9)


def fpr_at_recall(s, ink, r):
    s = np.nan_to_num(np.asarray(s, np.float64)); ink = np.asarray(ink, bool)
    pos = np.sort(s[ink])[::-1]
    k = max(int(np.ceil(r * len(pos))) - 1, 0)
    t = pos[k]                                         # the k+1 highest ink scores are >= t: recall >= r
    return {"threshold": round(float(t), 4), "recall": round(float((s[ink] >= t).mean()), 4),
            "fpr": round(float((s[~ink] >= t).mean()), 4)}


def score_block(s, ink, prob=False):
    s = np.nan_to_num(np.asarray(s, np.float64))
    d = {"auc": round(float(roc_auc(s, ink)), 4)}
    for r in RECALLS:
        d[f"at_recall_{int(r * 100)}"] = fpr_at_recall(s, ink, r)
    if prob:
        d["blank_gt_0.5"] = round(float((s[~ink] > 0.5).mean()), 4)
        d["ink_gt_0.5"] = round(float((s[ink] > 0.5).mean()), 4)
    return d


def ours_scores(v, offs):
    offs = np.asarray(offs)
    v = np.nan_to_num(np.asarray(v, np.float64))
    point = v[list(offs).index(0)]
    max4 = v[np.abs(offs) <= 4].max(0)
    far = v[(np.abs(offs) >= 8) & (np.abs(offs) <= 12)].max(0) if (np.abs(offs) >= 8).any() else None
    return point, max4, far


def argus_from_cache(seg, cache):
    import tifffile
    from bench.bench0841 import VOL9, segment_points
    P = segment_points(seg, Path(cache))
    f = sorted(glob.glob(str(Path(cache) / seg / f"*{VOL9}*argus-v3*.tif")))
    if not f:
        return None, P
    ref = tifffile.imread(f[0]).astype(np.float32)
    ry = np.clip(np.rint(P["render_yx"][:, 0]).astype(int), 0, ref.shape[0] - 1)
    rx = np.clip(np.rint(P["render_yx"][:, 1]).astype(int), 0, ref.shape[1] - 1)
    return ref[ry, rx], P


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--config", default="entry")   # the entry (infer.py --mode entry)
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    from bench.bench0841 import SEGMENTS
    od = Path(a.out_dir); cache = a.cache or str(od / "cache0841")
    res = {"note": __doc__.split("\n\n", 2)[2].strip().replace("\n", " "), "config": a.config, "segments": {}, "pooled": {}}
    pool = {}
    for seg in SEGMENTS:
        f = sorted(glob.glob(str(od / f"b2877_*.{seg[:14]}.{a.config}.npz")))
        if not f:
            print("missing", seg); continue
        d = np.load(f[0]); ink = d["ink"].astype(bool); offs = d["offsets"]
        point, max4, far = ours_scores(d["v"], offs)
        scores = {"ours_bench_point": (point, True), "ours_bench_max4": (max4, True)}
        fi = od / f"infer2877.{seg}.npz"
        if fi.exists():
            e = np.load(fi)
            assert len(e["ink"]) == len(ink) and (e["ink"] == d["ink"]).all(), "infer and bench points differ"
            ip, im, ifar = ours_scores(e["v"], e["offsets"])
            scores.update({"ours_infer_point": (ip, True), "ours_infer_max4": (im, True)})
        rv3 = d["ref_rv3"] if "ref_rv3" in d.files else None
        arg = d["ref_argus"] if "ref_argus" in d.files else None
        src = "bench npz"
        if arg is None:
            arg, P = argus_from_cache(seg, cache)
            src = "S3 map tif in the cache"
            assert arg is None or (P["ink"] == d["ink"]).all()
        if rv3 is not None and np.isfinite(rv3).all():
            scores["map_reader_v3"] = (rv3, False)
        if arg is not None:
            scores["map_argus_v3"] = (arg, False)
        row = {"points": int(len(ink)), "ink_points": int(ink.sum()), "blank_points": int((~ink).sum()), "argus_values_from": src}
        for k, (s, prob) in scores.items():
            row[k] = score_block(s, ink, prob)
            pool.setdefault(k, ([], [], prob))[0].append(np.asarray(s, np.float64)); pool[k][1].append(ink)
        if far is not None:
            row["ours_bench_off_sheet_gt_0.5"] = {"blank": round(float((far[~ink] > 0.5).mean()), 4),
                                                   "ink": round(float((far[ink] > 0.5).mean()), 4)}
        res["segments"][seg] = row
    for k, (ss, ii, prob) in pool.items():
        if len(ss) == len(res["segments"]):
            res["pooled"][k] = score_block(np.concatenate(ss), np.concatenate(ii), prob)
    segs = list(res["segments"])
    res["mean_of_segments"] = {}
    for k in res["pooled"]:
        m = {}
        for key, val in res["segments"][segs[0]][k].items():
            name = f"fpr_{key}" if isinstance(val, dict) else key
            m[name] = round(float(np.mean([(res["segments"][s][k][key]["fpr"] if isinstance(val, dict) else res["segments"][s][k][key])
                                           for s in segs])), 4)
        res["mean_of_segments"][k] = m
    res["reading"] = ("fpr at recall R: the share of labelled blank points the score calls ink when its threshold keeps R of the "
                      "ink points. threshold 0 means the score is 0 at more than 1 - R of the ink points (the slab missed "
                      "them), so every point is called ink at that recall. Lower fpr = fewer false positives.")
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    for k, v in res["pooled"].items():
        print(f"{k:20s} auc {v['auc']:.3f}  fpr@80 {v['at_recall_80']['fpr']:.3f}  fpr@90 {v['at_recall_90']['fpr']:.3f}"
              + (f"  blank>0.5 {v['blank_gt_0.5']:.3f}" if "blank_gt_0.5" in v else ""))


if __name__ == "__main__":
    main()
