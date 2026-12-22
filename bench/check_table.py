"""Check the one-command reproduction (env/repro.sh) against bench/expect_table.json, print the full metrics table and
write OUT_DIR/metrics.json.

  python bench/check_table.py OUT_DIR

Reads OUT_DIR/b2877_*.json (bench0841.py, configs of bench/cfg_entry.json: entry = THE ENTRY and, only when the image
has argus-v3 (build arg WITH_ARGUS=1), alt_argus = the same with argus-v3; blended as infer.py --seamless) and
OUT_DIR/infer2877.json (bench/score_zarr.py on the infer.py --mode entry --seamless zarr of the #2877 tiles).
Checked, per #2877 segment, for THE ENTRY (expect_table.json "entry_mode", infer.py --mode entry): bench max4 and
point; infer.py output max4 and point (12 values). Printed, not checked: mean3, bleed (far_near_ink), the argus-v3
alternatives alt_argus / alt_argus_fast when a run has them (never required), and the mesh baselines (the official 2D reader maps on the hand-made
mesh, scored at the same points: point AUC only).

Verdict: REPRO PASS only when all 12 expected values are set and every one is within tol and the reserved-region dry run
(OUT_DIR/reserved_dry_run.txt, env/repro.sh step 1b) ends with "DRY RUN OK"; REPRO FAIL (exit 1) when a
value is off or missing, or when the infer.py output is empty at the points (zero_at_point_frac > 0.5) or was made
with another mode; REPRO INCOMPLETE (exit 2) when some expected values are still null. The expected values come from
named runs (expect_table.json "source": run names and code hash), so PASS shows that this run reproduces those runs
within tol; it is a reproducibility check, not a proof that the numbers are right.
"""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECT = json.loads((HERE / "expect_table.json").read_text())
TOL = float(EXPECT.get("tol", 0.005))
COLS = ("point", "max4", "mean3", "far_near_ink", "n")
# old mode / config names (before 21.12.2026) = the new ones (ink3d/infer.py MODE_ALIASES; inlined: no torch import here)
MODE_ALIASES = {"quality_rv3": "entry", "quality": "alt_argus", "fast": "alt_argus_fast", "quality_v21": "alt_argus_v21",
                "draft": "alt_argus_draft"}


def canonical_mode(m):
    return MODE_ALIASES.get(m, m)

ENTRY = canonical_mode(EXPECT.get("entry_mode", "entry"))   # infer.py mode and bench0841 config name of the entry
CONFIGS = (ENTRY, "alt_argus", "alt_argus_fast")            # bench rows printed when present (only ENTRY is checked)


def short_ref(k):
    for tag in ("reader-v3", "argus-v3", "reader-v4", "ink9um-hybrid3d2d", "hybrid3d2d"):
        if tag in k:
            return "mesh " + tag
    return "mesh " + k[4:30]


def fmt(x):
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def main(out):
    out = Path(out)
    segs = {}
    for f in sorted(glob.glob(str(out / "b2877_*.json"))):
        segs.update(json.load(open(f))["segments"])
    inf_f = out / "infer2877.json"
    inf_all = json.load(open(inf_f)) if inf_f.exists() else {}
    inf = inf_all.get("sets", {})
    inf_mode = canonical_mode((inf_all.get("zarr_attrs") or {}).get("mode", "unknown"))  # recorded by score_zarr from the zarr's attributes
    inf_row = f"infer.py {inf_mode} --seamless"
    order = list(EXPECT["bench_entry"])
    table = {}
    for s in order:
        r = segs.get(s, {})
        rows = {}
        for cfg in CONFIGS:
            m = r.get(cfg + "_metrics")
            npz = sorted(glob.glob(str(out / f"b2877_*.{s[:14]}.{cfg}.npz")))
            if m is None and npz:                                     # older bench json: metrics from the profile npz
                import numpy as np
                sys.path.insert(0, str(HERE.parent))
                from bench.metrics import profile_metrics
                d = np.load(npz[0])
                m = profile_metrics(d["v"], d["ink"], d["offsets"] if "offsets" in d.files else None)
            if m is not None:
                rows[f"bench {cfg}"] = {k: m.get(k) for k in COLS}
        if s in inf:
            rows[inf_row] = {k: inf[s].get(k) for k in COLS + ("zero_at_point_frac",)}
        for k, v in sorted(r.items()):
            if k.startswith("ref_") and v is not None:
                rows[short_ref(k)] = {"point": v}
        table[s] = {"rows": rows, "crops": r.get("crops"), "sec": r.get("sec"), "points": r.get("points")}
    names = sorted({n for t in table.values() for n in t["rows"]},
                   key=lambda n: (n != f"bench {ENTRY}", not n.startswith("bench"), not n.startswith("infer"), n))
    print(f"{'segment':46s} {'row':30s} " + " ".join(f"{c:>12s}" for c in ("point", "+-4", "mean+-3", "bleed", "n")))
    for s in order:
        for n in names:
            v = table[s]["rows"].get(n)
            if v is not None:
                print(f"{s:46s} {n:30s} " + " ".join(f"{fmt(v.get(c)):>12s}" for c in COLS))
    means = {}
    for n in names:
        vals = [table[s]["rows"].get(n) for s in order]
        if all(v is not None for v in vals):
            means[n] = {c: (sum(v[c] for v in vals) / len(vals) if all(isinstance(v.get(c), float) for v in vals) else None) for c in COLS[:4]}
            print(f"{'mean of 3':46s} {n:30s} " + " ".join(f"{fmt(means[n].get(c)):>12s}" for c in COLS[:4]))
    # checks
    ok = True; checks = []; problems = []
    if inf and inf_mode != ENTRY:
        problems.append(f"the infer.py zarr was made with --mode {inf_mode}, not {ENTRY} (the entry)")
    for s in order:
        z = table.get(s, {}).get("rows", {}).get(inf_row, {}).get("zero_at_point_frac")
        if z is not None and z > 0.5:
            problems.append(f"infer.py output is 0 at {z:.0%} of the points of {s} (empty zarr?)")
    for key, row in (("bench_entry", f"bench {ENTRY}"), ("infer_entry", f"infer.py {ENTRY} --seamless")):
        for s, exp in EXPECT[key].items():
            got = table.get(s, {}).get("rows", {}).get(row, {})
            for metric, e in exp.items():
                v = got.get(metric)
                if e is None:
                    status = "REPORT" if v is not None else "MISSING (report only)"
                else:
                    status = "OK" if v is not None and abs(v - e) <= TOL else "MISMATCH"
                    ok &= status == "OK"
                checks.append({"check": key, "segment": s, "metric": metric, "got": v, "expect": e, "status": status})
    print()
    for c in checks:
        print(f"{c['check']:12s} {c['segment']:46s} {c['metric']:6s} got {fmt(c['got']):>6s} expect {fmt(c['expect']):>6s} {c['status']}")
    n_checked = sum(c["expect"] is not None for c in checks)
    print(f"checked {n_checked} of {len(checks)} values (tolerance {TOL}); the rest are reported only")
    dry = out / "reserved_dry_run.txt"                        # env/repro.sh step 1b: a failed dry run fails the reproduction
    if not dry.exists():
        problems.append("no reserved-region dry run in this output (reserved_dry_run.txt, env/repro.sh step 1b)")
    elif not any(line.startswith("DRY RUN OK") for line in dry.read_text().splitlines()):
        problems.append("the reserved-region dry run failed (reserved_dry_run.txt has no 'DRY RUN OK' line)")
    for p in problems:
        print("PROBLEM:", p)
    ok = ok and not problems
    verdict = "FAIL" if not ok else ("PASS" if n_checked == len(checks) == 12 else "INCOMPLETE")
    (out / "metrics.json").write_text(json.dumps({"table": table, "means": means, "checks": checks, "tol": TOL,
                                                  "pass": verdict == "PASS", "verdict": verdict, "checked": n_checked,
                                                  "problems": problems, "expect_source": EXPECT.get("source")},
                                                 indent=1, default=float))
    if verdict == "INCOMPLETE":
        print(f"REPRO INCOMPLETE: {len(checks) - n_checked} of {len(checks)} expected values are null (report only); "
              "fill bench/expect_table.json from one named run")
    else:
        print("REPRO", verdict)
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
