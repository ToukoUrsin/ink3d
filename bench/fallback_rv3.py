"""Report-only comparison of infer.py --mode quality_rv3 (reader-v3; the fallback in the R3 release, THE ENTRY since
20.12.2026; "fallback" in the output) with --mode quality (argus-v3; the entry in the R3 release; "entry" in the output), from bench0841.py profiles (npz with v over offsets -12..12, ink): per point set / segment, bench/metrics.py
point, max4 (+-4), mean3 and far_near_ink (bleed), for both, and their difference; means over groups of sets.
  python bench/fallback_rv3.py OUT_JSON --dir DIR [--entry-dir DIR] [--config quality_rv3] [--entry quality]
#2877: --dir = the bench0841 run with bench/cfg_fallback.json (configs quality_rv3), --entry-dir = env/repro.sh's /out
(config quality). Second benchmark: --dir = bench/clean/run_clean.sh's OUT/clean/bench, --entry l3c."""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.metrics import profile_metrics  # noqa: E402

KEYS = ("point", "max4", "mean3", "far_near_ink")


def load(d, cfg):
    out = {}
    for f in sorted(glob.glob(str(Path(d) / f"*.{cfg}.npz"))):
        parts = Path(f).name[:-4].split(".")
        if len(parts) < 3:
            continue
        z = np.load(f)
        m = profile_metrics(z["v"], z["ink"], z["offsets"] if "offsets" in z.files else None)
        out[".".join(parts[1:-1])] = {k: m.get(k) for k in KEYS + ("n",)}
    return out


def group(name):
    if name.startswith(("w058_", "w060_")):
        return "PHerc1447_windows"
    if name.startswith("PHerc1447_"):
        return "PHerc1447_tiles"
    if name.startswith("PHerc0846A_"):
        return "PHerc0846A"
    return "PHerc0841_2877"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--dir", required=True); ap.add_argument("--entry-dir", default=None)
    ap.add_argument("--config", default="quality_rv3"); ap.add_argument("--entry", default="quality")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    fb = load(a.dir, a.config)
    en = load(a.entry_dir or a.dir, a.entry)
    if not fb:
        raise SystemExit(f"no *.{a.config}.npz under {a.dir}")
    sets = {}
    for s, r in fb.items():
        row = {"fallback": r}
        if s in en:
            row["entry"] = en[s]
            row["fallback_minus_entry"] = {k: (None if r[k] is None or en[s][k] is None else round(r[k] - en[s][k], 4)) for k in KEYS}
        sets[s] = row
    groups = {}
    for s in sets:
        groups.setdefault(group(s), []).append(s)
    means = {}
    for g, ss in groups.items():
        means[g] = {"sets": len(ss)}
        for who in ("fallback", "entry"):
            if all(who in sets[s] for s in ss):
                means[g][who] = {k: round(float(np.mean([sets[s][who][k] for s in ss])), 4) for k in KEYS
                                 if all(sets[s][who][k] is not None for s in ss)}
        if "entry" in means[g]:
            means[g]["fallback_minus_entry"] = {k: round(means[g]["fallback"][k] - means[g]["entry"][k], 4)
                                                for k in means[g]["fallback"] if k in means[g]["entry"]}
    res = {"note": ("Report only (not checked). fallback = config " + a.config + " (infer.py --mode quality_rv3: the entry with reader-v3, "
                    "named on the prize page, instead of argus-v3); entry = config " + a.entry + " (infer.py --mode quality). "
                    "bench/metrics.py on bench/bench0841.py profiles blended as infer.py --seamless: point = AUC on the label mesh, "
                    "max4 = max over -4..+4 along the normal, mean3 = mean over -3..+3, far_near_ink = bleed (above 1 = more signal on "
                    "neighbouring sheets than on the labelled one). Means are unweighted over the sets of a group. " + a.note).strip(),
           "sets": sets, "means": means}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(means, indent=1))


if __name__ == "__main__":
    main()
