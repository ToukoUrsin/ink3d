"""Second-benchmark summary json (the format of docs/second_benchmark.json) from the bench0841 --points outputs and
the 2D control.

  python bench/clean/summarize.py OUT_JSON --bench-dir DIR [DIR ...] [--control2d control2d.json] [--all-configs]

Reads every DIR/<run>.<set>.<config>.npz written by bench0841.py (profile v over offsets -12..12, labels ink) and
computes bench/metrics.py metrics per set, under these labels: entry = config "entry" (THE ENTRY, infer.py --mode entry:
reader-v3, recto slab -4..3, dihedral TTA x8); stock_incrop = "A_stock" (incrop-3d-ink as published: its surface pass w27,
its read_ink with reader-v3, its slab -1..2; bench/cfg_ablation.json; report only). Only when the run had argus-v3 (image
build arg WITH_ARGUS=1; report only): alt_argus = config "alt_argus" (the entry with argus-v3, infer.py --mode alt_argus;
the entry until 20.12.2026), alt_argus_fast = "alt_argus_fast" (without the TTA), alt_argus_old_slab = "alt_argus_v21"
(alt_argus with the previous slab -1..2). Config names before 21.12.2026 (quality_rv3, l3c, fast, v21) are read as these.
--all-configs adds the informational slabs of bench/cfg_clean.json.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.metrics import profile_metrics  # noqa: E402

LABELS = {"entry": "entry", "alt_argus": "alt_argus", "alt_argus_fast": "alt_argus_fast", "alt_argus_v21": "alt_argus_old_slab",
          "A_stock": "stock_incrop",
          "quality_rv3": "entry", "l3c": "alt_argus", "fast": "alt_argus_fast", "v21": "alt_argus_old_slab"}   # + names before 21.12.2026
NOTE = ("Second benchmark (confirmation set): AUC of the 3D output at label points; max4 = max over -4..+4 voxels along the label "
        "mesh normal, point = on the mesh; far_near_ink = mean over ink points of max(|offset| 8..12) / max(|offset| <= 2). "
        "entry = the entry, infer.py --mode entry (reader-v3, slab -4..3, dihedral TTA x8); stock_incrop = incrop-3d-ink as "
        "published (its surface pass, its read with reader-v3, its slab -1..2; report only, not checked); only when the run had "
        "argus-v3 (report only): alt_argus = the entry with argus-v3 (infer.py --mode alt_argus), alt_argus_fast = alt_argus "
        "without the TTA, alt_argus_old_slab = alt_argus with the previous slab -1..2. Blended stride 128 (infer.py --seamless "
        "blending). Points: PHerc1447 windows from bench/prep1447.py; PHerc1447 tiles (bench/clean/build_1447_tiles.py) and "
        "PHerc0846A sheets (bench/clean/build_846a.py), 4 tiles of 104 px per segment, 40k points. Rebuilt by bench/clean/run_clean.sh.")
CONTROL_NOTE = ("2D positive control (bench/clean/control2d.py): reader-v3 and, when the run had argus-v3, argus-v3 (base weights, no "
                "TTA) read on a 17-layer render of the LABEL MESH at the same tiles (uses the mesh, so not a mesh-free method), layers "
                "along +n (recto side), centred on the mesh; mean2 = mean of the two readers' probabilities (only with both).")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--bench-dir", nargs="+", required=True)
    ap.add_argument("--control2d", default=""); ap.add_argument("--all-configs", action="store_true")
    a = ap.parse_args(argv)
    sets = {}
    for d in a.bench_dir:
        for f in sorted(glob.glob(str(Path(d) / "*.npz"))):
            parts = Path(f).name[:-4].split(".")
            if len(parts) < 3:
                continue
            name, cfg = ".".join(parts[1:-1]), parts[-1]
            label = LABELS.get(cfg, cfg if a.all_configs else None)
            if label is None:
                continue
            z = np.load(f)
            m = profile_metrics(z["v"], z["ink"], z["offsets"] if "offsets" in z.files else None)
            sets.setdefault(name, {})[label] = {k: m[k] for k in ("point", "max4", "max1", "mean3", "far_near_ink", "n") if k in m}
    res = {"note": NOTE, "sets": sets}
    if a.control2d:
        res["control_2d_note"] = CONTROL_NOTE
        res["control_2d"] = json.loads(Path(a.control2d).read_text())["control_2d"]
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in sets.items():
        print(k, {lab: (r.get("point"), r.get("max4"), r.get("far_near_ink")) for lab, r in v.items()})


if __name__ == "__main__":
    main()
