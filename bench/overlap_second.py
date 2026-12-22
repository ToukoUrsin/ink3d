"""The superset rule of bench/overlap2877.py on the second benchmark: drop every label point that a 256^3 crop touching an
atlas-mini-h-allowed training window (geometry only, no ink) of the same scan could produce, i.e. every point p with
low - 256 < p < low + 128 + 256 on every axis for some window at low (zyx) on that scan, and score the rest.
Inputs are the outputs of bench/clean/run_clean.sh: OUT/clean/pts/<set>.npz (label points, key zyx) and the bench0841
profiles OUT/clean/bench/<run>.<set>.<config>.npz (v over offsets -12..12, ink). Scans: PHerc1447 20250521151220 for the
PHerc1447 tiles and windows, PHerc0846A 20250728152254 for the 846A sheets (the volumes of run_clean.sh).
max4 = AUC of the max over offsets --offsets LO HI (default -4 4), point = offset 0, both by bench/metrics.py
(points with no value on the mesh dropped, other missing samples 0).
  python bench/overlap_second.py CLEAN_DIR WINDOWS_JSON OUT_JSON [--config entry] [--also alt_argus ...] [--offsets -4 4]
(config entry = the entry, infer.py --mode entry; alt_argus = infer.py --mode alt_argus (argus-v3, only when the run has it); --also adds other
configs of the same run under "also")"""
import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.metrics import profile_metrics  # noqa: E402

SCANS = {"PHerc1447": "20250521151220", "PHerc0846A": "20250728152254"}


def scan_of(set_name):
    return SCANS["PHerc0846A"] if set_name.startswith("PHerc0846A") else SCANS["PHerc1447"]


def near_windows(zyx, low):
    near = np.zeros(len(zyx), bool)
    if not len(low):
        return near
    for i in range(0, len(zyx), 4096):
        z = zyx[i:i + 4096, None, :]
        near[i:i + 4096] = ((z > low[None] - 256) & (z < low[None] + 128 + 256)).all(-1).any(-1)
    return near


def band(v, offsets, lo, hi):
    """Rows lo..hi of the profile, max over them as one row at offset 0 (what profile_metrics scores as point)."""
    O = np.asarray(offsets)
    sel = (O >= lo) & (O <= hi)
    assert sel.sum() == hi - lo + 1 and 0 in O, f"offsets {lo}..{hi} not all in the npz"
    p0 = v[list(O).index(0)]
    m = np.nan_to_num(v[sel], nan=-np.inf).max(0)
    m = np.where(np.isnan(p0), np.nan, np.maximum(m, 0))   # NaN on the mesh = not scored; other NaN count as 0
    return m, p0


def score(clean, cfg, windows, lo, hi):
    out = {}
    for f in sorted(glob.glob(str(Path(clean) / "bench" / f"*.{cfg}.npz"))):
        parts = Path(f).name[:-4].split(".")
        if len(parts) < 3:
            continue
        name = ".".join(parts[1:-1])
        d = np.load(f)
        pf = Path(clean) / "pts" / f"{name}.npz"
        P = np.load(pf if pf.exists() else Path(clean) / "pts" / f"points_{name}.npz")   # windows: pts/points_w058_0.npz
        Z = P["zyx"].astype(np.float64)
        assert len(Z) == len(d["ink"]) and (P["ink"] == d["ink"]).all(), f"{name}: points and profile differ"
        keep = ~near_windows(Z, windows.get(scan_of(name), np.zeros((0, 3))))
        O = d["offsets"] if "offsets" in d.files else np.arange(len(d["v"])) - (len(d["v"]) - 1) // 2
        m, p0 = band(d["v"], O, lo, hi)

        def auc(rows, sel):
            if sel.sum() == 0:
                return None
            r = profile_metrics(rows[None][:, sel], d["ink"][sel], [0])["point"]
            return r
        out[name] = {
            "points": int(len(Z)), "kept": int(keep.sum()),
            "max4_all": auc(m, np.ones(len(Z), bool)), "max4_kept": auc(m, keep),
            "point_all": auc(p0, np.ones(len(Z), bool)), "point_kept": auc(p0, keep)}
    return out


def summary(sets):
    win = [k for k in sets if k.startswith(("w058_", "w060_"))]
    s = {}
    if win:
        for k in ("max4", "point"):
            s[f"1447_windows_{k}_mean_all"] = round(float(np.mean([sets[w][f"{k}_all"] for w in win])), 3)
            ks = [sets[w][f"{k}_kept"] for w in win if sets[w][f"{k}_kept"] is not None]
            s[f"1447_windows_{k}_mean_kept"] = round(float(np.mean(ks)), 3) if ks else None
    for t in ("w058", "w060"):
        r = sets.get(f"PHerc1447_{t}")
        if r:
            s[f"1447_tiles_{t}_max4_all_kept"] = [None if r[k] is None else round(r[k], 3) for k in ("max4_all", "max4_kept")]
            s[f"1447_tiles_{t}_point_all_kept"] = [None if r[k] is None else round(r[k], 3) for k in ("point_all", "point_kept")]
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("clean"); ap.add_argument("windows"); ap.add_argument("out")
    ap.add_argument("--config", default="entry"); ap.add_argument("--also", nargs="*", default=[])
    ap.add_argument("--offsets", type=int, nargs=2, default=[-4, 4], metavar=("LO", "HI"))
    a = ap.parse_args(argv)
    raw = Path(a.windows).read_bytes()
    W = json.loads(raw)
    windows = {sid: np.array([w["low"][::-1] for w in W if f"/volumes/{sid}" in w["scan"] or sid in w["scan"]], np.float64)
               for sid in SCANS.values()}
    lo, hi = a.offsets
    sets = score(a.clean, a.config, windows, lo, hi)
    if not sets:
        raise SystemExit(f"no {a.config} profiles under {a.clean}/bench")
    res = {"note": (f"Superset rule of bench/overlap2877.py applied to the second benchmark: drop every label point that a 256^3 crop "
                    f"touching an atlas-mini-h-allowed training window (geometry only, no ink) of the same scan could produce. Windows on "
                    f"PHerc1447 {SCANS['PHerc1447']}: {len(windows[SCANS['PHerc1447']])}; on PHerc0846A {SCANS['PHerc0846A']}: "
                    f"{len(windows[SCANS['PHerc0846A']])}. Config {a.config} (entry = the entry, infer.py --mode entry; alt_argus = --mode alt_argus, argus-v3); max4 = max over "
                    f"{lo}..{hi} voxels along the label-mesh normal, point = on the mesh. Written by bench/overlap_second.py from the outputs "
                    f"of bench/clean/run_clean.sh. Windows list sha256 {hashlib.sha256(raw).hexdigest()}."),
           "config": a.config, "offsets": [lo, hi], "sets": sets, "summary": summary(sets)}
    if a.also:
        res["also"] = {}
        for c in a.also:
            s = score(a.clean, c, windows, lo, hi)
            if not s:                                   # e.g. alt_argus in a run without argus-v3 (default image)
                print(f"--also {c}: no profiles under {a.clean}/bench, skipped")
                continue
            res["also"][c] = {"sets": s, "summary": summary(s)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in sets.items():
        print(k, {kk: (round(x, 4) if isinstance(x, float) else x) for kk, x in v.items()})
    print("SUMMARY", json.dumps(res["summary"]))


if __name__ == "__main__":
    main()
