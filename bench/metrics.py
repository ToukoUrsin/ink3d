"""Label-point metrics of a profile along the label-mesh normal (numpy only).

v: (offsets, points) model values sampled at point + offset * n (n = recto-side unit normal of the label mesh), NaN
where no crop covered the sample; ink: (points,) bool labels; offsets: the integer offsets of v's rows.
  point         AUC at offset 0 (on the label mesh)
  max1/2/4      AUC of the max over offsets -k..+k (max4 = the "+-4" band-max of the write-up)
  mean3         AUC of the mean over offsets -3..+3
  far_near_ink  bleed: mean over ink points of max(|offset| 8..12) / mean over ink points of max(|offset| <= 2);
                above 1 = more signal on the neighbouring sheets than on the labelled one (needs offsets to +-12)
AUC is the rank (Mann-Whitney) AUC with average ranks for ties. Points with NaN at offset 0 are dropped; other NaN
samples count as 0 (as in the clean-set analysis).

  python bench/metrics.py PROFILE.npz ...   (npz with v, ink and optionally offsets, e.g. bench0841 / score_zarr output)
"""
import json
import sys

import numpy as np


def rankdata(s):
    s = np.asarray(s, float); o = np.argsort(s, kind="mergesort"); ss = s[o]
    r = np.empty(len(s))
    _, first, cnt = np.unique(ss, return_index=True, return_counts=True)
    r[o] = np.repeat(first + (cnt + 1) / 2.0, cnt)
    return r


def auc(y, s):
    """Rank AUC of scores s for binary labels y; None if a class is empty."""
    y = np.asarray(y, bool); s = np.asarray(s, float)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def default_offsets(n_rows):
    h = (n_rows - 1) // 2
    return np.arange(-h, h + 1)


def profile_metrics(v, ink, offsets=None):
    v = np.asarray(v, np.float64); ink = np.asarray(ink, bool)
    O = np.asarray(default_offsets(len(v)) if offsets is None else offsets)
    if 0 not in O:
        raise ValueError("offsets must contain 0")
    ok = ~np.isnan(v[list(O).index(0)])
    vv = np.nan_to_num(v[:, ok]); y = ink[ok]
    r = {"point": auc(y, vv[list(O).index(0)])}
    for k in (1, 2, 4):
        if (np.abs(O) == k).sum() == 2:
            r[f"max{k}"] = auc(y, vv[np.abs(O) <= k].max(0))
    if (np.abs(O) == 3).sum() == 2:
        r["mean3"] = auc(y, vv[np.abs(O) <= 3].mean(0))
    far = (np.abs(O) >= 8) & (np.abs(O) <= 12)
    if far.any() and y.any():
        near = vv[np.abs(O) <= 2].max(0)[y].mean()
        r["far_near_ink"] = float(vv[far].max(0)[y].mean() / max(near, 1e-9))
    r["n"] = int(ok.sum()); r["coverage"] = float(ok.mean()) if len(ok) else 0.0
    r["ink_fraction"] = float(y.mean()) if len(y) else None
    return {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}


if __name__ == "__main__":
    out = {}
    for f in sys.argv[1:]:
        d = np.load(f)
        out[f.split("/")[-1]] = profile_metrics(d["v"], d["ink"], d["offsets"] if "offsets" in d.files else None)
    print(json.dumps(out, indent=1))
