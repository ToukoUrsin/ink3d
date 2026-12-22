"""Check a second-benchmark summary against bench/clean/expect_clean.json: every checked value must be present and within
tol (0.01): THE ENTRY (label entry, infer.py --mode entry, reader-v3), point and max4 AUC per point set, and the reader-v3
column of the 2D positive control (control_2d: reader-v3 on a render of the label mesh, AUC per point set). An expected
value of null is a FAILURE ("not set"): every checked value must be filled from a named run before the check can pass.
Nothing that needs argus-v3 is checked: expect_clean.json "report_only" holds the expected values of the argus-v3 rows
(alt_argus, alt_argus_fast, alt_argus_old_slab; the control's argus-v3 and mean2 columns). When a run has them (image
built with --build-arg WITH_ARGUS=1) they are compared and printed as report only; when they are absent (the default
image) that is said once. Labels in the summary that expect_clean.json does not list (stock_incrop: incrop-3d-ink as
published) are printed after the check as report only. Prints a table and CLEAN PASS or CLEAN FAIL (exit 1).
The expected values come from named runs (expect_clean.json "source"); PASS shows this run reproduces them within tol.

  python bench/clean/check_clean.py OUT/clean/second_benchmark.json [--expect bench/clean/expect_clean.json] [--tol T]
"""
import argparse
import json
import sys
from pathlib import Path


def items_of(got, exp):
    """(set, label, metric, expected, got) for the sets and control_2d sections of exp."""
    items = [(name, lab, k, e, got.get("sets", {}).get(name, {}).get(lab, {}).get(k))
             for name, labs in exp.get("sets", {}).items() for lab, vals in labs.items() for k, e in vals.items()]
    items += [(name, "control_2d", k, e, got.get("control_2d", {}).get(name, {}).get(k))
              for name, vals in exp.get("control_2d", {}).items() for k, e in vals.items()]
    return items


def check(got, exp, tol):
    rows, bad, n = [], 0, 0
    for name, lab, k, e, g in items_of(got, exp):
        n += 1
        if e is None:                                  # an unfilled expectation is a failure, never a silent skip
            bad += 1
            rows.append((name, lab, k, e, g, None))
            continue
        ok = g is not None and abs(g - e) <= tol
        bad += not ok
        rows.append((name, lab, k, e, g, ok))
    return rows, bad, n


def fmt(v):
    return "-" if v is None else f"{v:9.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--expect", default=str(Path(__file__).with_name("expect_clean.json")))
    ap.add_argument("--tol", type=float, default=None)
    a = ap.parse_args(argv)
    exp = json.loads(Path(a.expect).read_text())
    tol = a.tol if a.tol is not None else float(exp.get("tol", 0.01))
    got = json.loads(Path(a.summary).read_text())
    rows, bad, n = check(got, exp, tol)
    print(f"{'set':34s} {'config':10s} {'metric':16s} {'expected':>9s} {'got':>9s}")
    for name, lab, k, e, g, ok in rows:
        flag = "  <-- expected value not set (FAIL)" if ok is None else ("" if ok else "  <-- off")
        print(f"{name:34s} {lab:10s} {k:16s} {fmt(e):>9s} {fmt(g):>9s}{flag}")
    print(f"checked {n} values, tolerance {tol}: {n - bad} within, {bad} off, missing or not set "
          f"({sum(r[5] is None for r in rows)} expected values not set)")
    ro = exp.get("report_only") or {}
    ro_items = items_of(got, ro)
    present = [it for it in ro_items if it[4] is not None]
    if ro_items:
        if not present:
            print(f"report only, not checked: the {len(ro_items)} argus-v3 values of expect_clean.json report_only (alt_argus, "
                  "alt_argus_fast, alt_argus_old_slab, control argus-v3/mean2) are absent from this run (the image has no "
                  "argus-v3 unless built with --build-arg WITH_ARGUS=1)")
        else:
            within = sum(e is not None and abs(g - e) <= tol for _, _, _, e, g in present)
            print(f"report only, not checked (argus-v3 rows; {len(present)} of {len(ro_items)} present, {within} within tol):")
            for name, lab, k, e, g in ro_items:
                st = "absent" if g is None else ("within tol" if e is not None and abs(g - e) <= tol else "off")
                print(f"{name:34s} {lab:18s} {k:16s} {fmt(e):>9s} {fmt(g):>9s}  {st} (report only)")
    known = {(name, lab) for name, labs in exp.get("sets", {}).items() for lab in labs}
    known |= {(name, lab) for name, labs in ro.get("sets", {}).items() for lab in labs}
    extra = [(name, lab, r) for name, labs in got.get("sets", {}).items() for lab, r in labs.items() if (name, lab) not in known]
    if extra:
        print("report only (not checked):")
        for name, lab, r in extra:
            print(f"{name:34s} {lab:12s} point {r.get('point', float('nan')):.4f}  max4 {r.get('max4', float('nan')):.4f}  "
                  f"bleed {r.get('far_near_ink', float('nan')):.4f}")
    print("CLEAN PASS" if bad == 0 and n > 0 else "CLEAN FAIL")
    return 0 if bad == 0 and n > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
