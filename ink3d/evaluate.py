"""ROC-AUC used by the benchmarks (bench/). The crop-tiling scorer of the abandoned student path (score_segment) is in
dev/student/evaluate_extra.py.

Original harness note: score a 3D crop predictor (or a precomputed 3D prediction) on a labelled surface.

Protocol (mirrors the community benchmark idea of villa PR #2877): for each labelled surface pixel take the
3D prediction at the surface point ('point') and the max over a normal band of +-k voxels ('band_max');
ROC-AUC against the 2D ink label within the supervision mask. Crops are tiled over the segment's
bounding box; each surface point is read from the crop whose inner region contains it, so the predictor
never sees anything but one crop.
"""
from __future__ import annotations

import numpy as np


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, np.float64).ravel(); labels = np.asarray(labels, bool).ravel()
    npos, nneg = int(labels.sum()), int((~labels).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty_like(s)
    # average ranks for ties
    i = 0; n = len(s)
    r = np.arange(1, n + 1, dtype=np.float64)
    _, idx, cnt = np.unique(s, return_index=True, return_counts=True)
    for a, c in zip(idx, cnt):
        r[a:a + c] = r[a:a + c].mean()
    ranks[order] = r
    return float((ranks[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))
