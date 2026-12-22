"""Bootstrap 95 % intervals for the #2877 headline and the ablation steps (resampling tiles), and for the second
benchmark (resampling its tiles, sheets and windows).

  python bench/bootstrap.py --b2877 OUT [--ablation ABL_DIR] [--clean CLEAN_BENCH_DIR --clean-points PTS_DIR] \
      [--draws 2000] [--seed 0] --out bootstrap.json
  python bench/bootstrap.py --merge A.json B.json --out docs/bootstrap.json

#2877: the 6 evaluation tiles (bench0841.DEFAULT_TILES, 104 x 104 label px; 3 + 2 + 1 per segment) are the resampling
unit. Per tile and config: AUC at the point (offset 0) and +-4 (max over offsets -4..+4), from the per-point profiles
(bench0841 npz OUT/b2877_*.<seg>.<config>.npz; infer.py's own output: OUT/infer2877.<segment>.npz, same points and
order, tiles from the bench npz). Statistic = mean of the per-tile AUCs over the drawn tiles; 2000 draws of 6 tiles
with replacement; 95 % interval = 2.5th..97.5th percentile. The observed mean of per-tile AUCs differs slightly from the
headline (per-segment AUC over all points of a segment, then the mean of 3 segments), which is given next to it.
#2877 entry run (env/repro.sh outputs): configs entry (THE ENTRY, infer.py --mode entry, reader-v3), alt_argus (the same
with argus-v3; only when the run had argus-v3, image build arg WITH_ARGUS=1) and infer.py's own output (infer_entry); with
--ablation also, on the same points and tiles, the ablation run's A_stock (incrop-3d-ink as published) and quality_v21
(argus-v3, the previous slab -1..2) as abl_A_stock and abl_quality_v21, and its quality (= alt_argus, argus-v3) as
abl_quality. Paired deltas: entry - alt_argus (when present), entry - abl_quality (argus-v3 from the ablation run, so the
reader comparison is there without argus-v3 in this image), entry - abl_A_stock, entry - abl_quality_v21 (old slab). Old config names in a run directory (quality_rv3, quality, fast)
are read as entry, alt_argus, alt_argus_fast.
Ablation steps (docs/ablation.md, configs of bench/cfg_ablation.json, npz ABL_DIR/abl_*.<seg>.<config>.npz): paired
deltas (config b - config a on the same drawn tiles), with the share of draws where the delta is <= 0.
Second benchmark (bench/clean/run_clean.sh outputs): units = tiles of the PHerc1447 tile sets (2 x 4), sheets of
PHerc0846A (7; per-sheet AUC over its 4 tiles), and the 4 PHerc1447 windows; configs (labels of bench/clean/summarize.py)
entry (THE ENTRY), alt_argus (argus-v3), alt_argus_fast (alt_argus without the TTA), alt_argus_old_slab (alt_argus with
the previous slab -1..2), stock_incrop (incrop-3d-ink as published, config A_stock); the alt_argus* configs only when the
run had argus-v3. Deltas entry - alt_argus, entry - stock_incrop, entry - alt_argus_old_slab (the slab and the reader
together), alt_argus - alt_argus_old_slab (the slab alone), alt_argus - alt_argus_fast, alt_argus_fast - alt_argus_old_slab;
deltas whose configs are missing are skipped.
Nothing here is heavy: AUCs are computed once per unit, the draws only resample unit indices.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d.evaluate import roc_auc  # noqa: E402

ABL_STEPS = [("A_stock", "B_ours_rv3"), ("B_ours_rv3", "C_draft"), ("C_draft", "D_ctx"), ("D_ctx", "quality_v21"),
             ("quality_v21", "quality"), ("quality", "fast"), ("D_ctx", "fast"), ("A_stock", "fast"), ("A_stock", "quality")]
CLEAN_LABELS = {"entry": "entry", "alt_argus": "alt_argus", "alt_argus_fast": "alt_argus_fast", "alt_argus_v21": "alt_argus_old_slab",
                "A_stock": "stock_incrop",
                # config names before 21.12.2026
                "quality_rv3": "entry", "l3c": "alt_argus", "fast": "alt_argus_fast", "v21": "alt_argus_old_slab"}
CLEAN_STEPS = [("alt_argus", "entry"), ("stock_incrop", "entry"), ("alt_argus_old_slab", "entry"), ("alt_argus_old_slab", "alt_argus"),
               ("alt_argus_fast", "alt_argus"), ("alt_argus_old_slab", "alt_argus_fast")]
ENTRY = "entry"                            # bench0841 config of the entry (= infer.py --mode entry)
B2877_ALIASES = {"quality_rv3": "entry", "quality": "alt_argus", "fast": "alt_argus_fast"}   # old repro config names
B2877_STEPS = [("alt_argus", ENTRY), ("abl_quality", ENTRY), ("abl_A_stock", ENTRY), ("abl_quality_v21", ENTRY), (ENTRY, "infer_" + ENTRY),
               ("abl_quality", "alt_argus"), ("alt_argus_fast", "alt_argus")]   # missing configs are skipped


def unit_aucs(v, offs, ink, groups):
    """{metric: array over units} for unit index arrays groups (list of boolean masks)."""
    offs = np.asarray(offs); v = np.nan_to_num(np.asarray(v, np.float64))
    point = v[list(offs).index(0)]; max4 = v[np.abs(offs) <= 4].max(0)
    return {"point": np.array([roc_auc(point[g], ink[g]) for g in groups]),
            "max4": np.array([roc_auc(max4[g], ink[g]) for g in groups])}


def ci(x):
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]


def boot(table, steps, draws, seed, n_units):
    """table: {config: {metric: per-unit AUC array}}; returns per-config mean + CI and paired step deltas."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_units, (draws, n_units))
    out = {"configs": {}, "steps": {}}
    for c, mets in table.items():
        out["configs"][c] = {m: {"mean_of_units": round(float(a.mean()), 4), "ci95": ci(a[idx].mean(1)),
                                 "per_unit": [round(float(x), 4) for x in a]} for m, a in mets.items()}
    for a_, b_ in steps:
        if a_ in table and b_ in table:
            out["steps"][f"{a_} -> {b_}"] = {}
            for m in table[a_]:
                d = table[b_][m] - table[a_][m]
                bd = d[idx].mean(1)
                out["steps"][f"{a_} -> {b_}"][m] = {"delta": round(float(d.mean()), 4), "ci95": ci(bd),
                                                    "share_of_draws_delta_le_0": round(float((bd <= 0).mean()), 4)}
    return out


def tiles_2877(d, seg):
    from bench.bench0841 import DEFAULT_TILES, TILE
    yx = d["grid_yx"]
    return [(yx[:, 0] >= ty) & (yx[:, 0] < ty + TILE) & (yx[:, 1] >= tx) & (yx[:, 1] < tx + TILE) for ty, tx in DEFAULT_TILES[seg]]


def section_2877(npz_glob, extra=None):
    """npz_glob(seg, cfg) -> path; returns ({config: {metric: per-tile AUCs}}, headline per config, tile names)."""
    from bench.bench0841 import DEFAULT_TILES, SEGMENTS
    table, head, names = {}, {}, []
    first = True
    for seg in SEGMENTS:
        cfgs = npz_glob(seg)
        if not cfgs:
            continue
        ref = np.load(next(iter(cfgs.values())))
        groups = tiles_2877(ref, seg); ink = ref["ink"].astype(bool)
        names += [f"{seg[:14]} tile {ty},{tx}" for ty, tx in DEFAULT_TILES[seg]]
        allc = dict(cfgs)
        for name, f in (extra or {}).get(seg, {}).items():
            allc[name] = f
        for c, f in allc.items():
            d = np.load(f)
            if len(d["ink"]) != len(ink) or not (d["ink"].astype(bool) == ink).all() or \
                    ("grid_yx" in d.files and "grid_yx" in ref.files and not np.array_equal(d["grid_yx"], ref["grid_yx"])):
                raise SystemExit(f"{f}: other points than the bench npz")
            u = unit_aucs(d["v"], d["offsets"], ink, groups)
            for m, a in u.items():
                table.setdefault(c, {}).setdefault(m, []).extend(a.tolist())
            seg_u = unit_aucs(d["v"], d["offsets"], ink, [np.ones(len(ink), bool)])
            for m, a in seg_u.items():
                head.setdefault(c, {}).setdefault(m, []).append(float(a[0]))
    table = {c: {m: np.array(v) for m, v in ms.items()} for c, ms in table.items() if len(next(iter(ms.values()))) == len(names)}
    head = {c: {m: round(float(np.mean(v)), 4) for m, v in ms.items()} for c, ms in head.items() if c in table}
    return table, head, names


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2877", default="")
    ap.add_argument("--ablation", default="")
    ap.add_argument("--clean", default="")
    ap.add_argument("--clean-points", default="")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.merge:
        res = {}
        for f in a.merge:
            for k, v in json.loads(Path(f).read_text()).items():
                if k == "note" and k in res:
                    continue
                res[k] = v
        Path(a.out).write_text(json.dumps(res, indent=1)); print("merged", list(res)); return
    res = {"note": __doc__.split("\n\n", 2)[2].strip().replace("\n", " "), "draws": a.draws, "seed": a.seed}
    if a.b2877:
        od = Path(a.b2877)

        def g(seg):
            cf = {f.rsplit(".", 2)[-2]: f for f in sorted(glob.glob(str(od / f"b2877_*.{seg[:14]}.*.npz")))}
            return {B2877_ALIASES.get(c, c): f for c, f in cf.items()}
        extra = {}
        from bench.bench0841 import SEGMENTS
        for seg in SEGMENTS:
            fi = od / f"infer2877.{seg}.npz"
            if fi.exists():
                im = (json.loads((od / "infer2877.json").read_text()).get("zarr_attrs") or {}).get("mode", "unknown")
                extra[seg] = {"infer_" + B2877_ALIASES.get(im, im): str(fi)}
        if a.ablation:                                    # the ablation run's base and old-slab configs on the same points
            for seg in SEGMENTS:
                for c in ("A_stock", "quality_v21", "quality"):
                    fa = sorted(glob.glob(str(Path(a.ablation) / f"abl_*.{seg[:14]}.{c}.npz")))
                    if fa:
                        extra.setdefault(seg, {})["abl_" + c] = fa[0]
        table, head, names = section_2877(g, extra)
        res["b2877_entry_run"] = {"source": str(od), "ablation_source": a.ablation or None, "units": names,
                                  "headline_mean_of_segments": head, **boot(table, B2877_STEPS, a.draws, a.seed, len(names))}
    if a.ablation:
        ad = Path(a.ablation)

        def ga(seg):
            return {f.rsplit(".", 2)[-2]: f for f in sorted(glob.glob(str(ad / f"abl_*.{seg[:14]}.*.npz")))}
        table, head, names = section_2877(ga)
        res["b2877_ablation"] = {"source": str(ad), "units": names, "headline_mean_of_segments": head,
                                 **boot(table, ABL_STEPS, a.draws, a.seed, len(names))}
    if a.clean:
        cd = Path(a.clean); sec = {}
        per = {}                                                           # set -> {label: npz}
        for f in sorted(glob.glob(str(cd / "*.npz"))):
            parts = Path(f).name[:-4].split(".")
            if len(parts) >= 3 and parts[-1] in CLEAN_LABELS:
                per.setdefault(".".join(parts[1:-1]), {})[CLEAN_LABELS[parts[-1]]] = f
        groups = {"PHerc1447_tiles": [s for s in per if s.startswith("PHerc1447_")],
                  "PHerc0846A_sheets": [s for s in per if s.startswith("PHerc0846A_")],
                  "PHerc1447_windows": [s for s in per if s.startswith("w0")]}
        for gname, sets in groups.items():
            if not sets:
                continue
            table, names = {}, []
            for s in sorted(sets):
                d0 = np.load(next(iter(per[s].values())))
                ink = d0["ink"].astype(bool)
                if gname == "PHerc1447_tiles":
                    tile = d0["tile"] if "tile" in d0.files else np.load(Path(a.clean_points) / f"{s}.npz")["tile"]
                    masks = [tile == k for k in np.unique(tile) if k >= 0]
                    names += [f"{s} tile {k}" for k in np.unique(tile) if k >= 0]
                else:
                    masks = [np.ones(len(ink), bool)]; names.append(s)
                for lab, f in per[s].items():
                    d = np.load(f)
                    for m, arr in unit_aucs(d["v"], d["offsets"], ink, masks).items():
                        table.setdefault(lab, {}).setdefault(m, []).extend(arr.tolist())
            table = {c: {m: np.array(v) for m, v in ms.items()} for c, ms in table.items() if len(ms["point"]) == len(names)}
            sec[gname] = {"units": names, **boot(table, CLEAN_STEPS, a.draws, a.seed, len(names))}
        res["second_benchmark"] = {"source": str(cd), **sec}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict) and "configs" in v:
            for c, ms in v["configs"].items():
                print(k, c, {m: (x["mean_of_units"], x["ci95"]) for m, x in ms.items()})
            for s, ms in v["steps"].items():
                print(k, s, {m: (x["delta"], x["ci95"]) for m, x in ms.items()})


if __name__ == "__main__":
    main()
