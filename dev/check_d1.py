import sys, glob, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from dev.student.targets import load_sample
rows = []
for f in sorted(glob.glob(sys.argv[1]))[:40]:
    s, m = load_sample(f)
    ct = s["ct"].astype(float); w = s["w_ink"]; ink = s["ink"]
    slab = s["recto"] > 0
    lab = w > 0
    # slab voxels: those with ink target defined (charted) -> weight from confidence; negatives have fixed weights 0.3/0.15
    neg_int = (np.abs(w.astype(int) - 76) <= 1) & (ink == 0)
    neg_air = (np.abs(w.astype(int) - 38) <= 1) & (ink == 0)
    rows.append({"f": Path(f).name[:40], "recto_ct": round(ct[slab].mean(), 1), "int_ct": round(ct[neg_int].mean(), 1) if neg_int.any() else None,
                 "air_ct": round(ct[neg_air].mean(), 1) if neg_air.any() else None, "ink_frac": round(float((ink[lab] > 127).mean()), 3),
                 "ct_ink": round(ct[(ink > 160) & slab].mean(), 1) if ((ink > 160) & slab).any() else None,
                 "ct_noink": round(ct[(ink < 90) & slab & lab].mean(), 1) if ((ink < 90) & slab & lab).any() else None})
for r in rows: print(json.dumps(r))
