"""PHerc1447: recto side of the human-labelled meshes (w058, w060; z 11.0k-14.5k, below the reserved third) with each umbilicus file.
CPU, about a minute:  python bench/prep1447.py PTS_DIR && python docs/umbilicus_mesh_side.py PTS_DIR

A mesh has one consistent normal field, so the right side is the same sign everywhere on it; "right" = the majority sign over the three
files. Prints the share of mesh points where each file gives that side, and how often the files agree."""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ink3d import tifxyz  # noqa: E402
from ink3d.infer import load_umbilicus  # noqa: E402

FILES = {"hand-made": "handmade", "core": "estimated_core", "legacy": "estimated"}
out = {}
for w in ("w058", "w060"):
    xyz = np.stack([tifffile.imread(Path(sys.argv[1]) / "src" / w / "tifxyz" / f"{c}.tif").astype(float) for c in "xyz"], -1)
    xyz[(xyz <= 0).all(-1)] = np.nan
    n = tifxyz.normals_xyz(xyz)
    ok = np.isfinite(xyz).all(-1) & np.isfinite(n).all(-1)
    p, n = xyz[ok][:, ::-1], n[ok][:, ::-1]                          # zyx
    side = {}
    for name, d in FILES.items():
        u = load_umbilicus(str(ROOT / "data" / "umb" / d / "PHerc1447.json"))
        c = np.stack([np.interp(p[:, 0], u[:, 0], u[:, k]) for k in (1, 2)], 1)
        side[name] = np.sign(((c - p[:, 1:]) * n[:, 1:]).sum(1))
    right = np.sign(sum(side.values()).sum())
    out[w] = {"points": len(p), "z": [round(float(p[:, 0].min())), round(float(p[:, 0].max()))],
              "right_side": {k: round(float((s == right).mean()), 4) for k, s in side.items()},
              "hand_made_equals_core": round(float((side["hand-made"] == side["core"]).mean()), 4),
              "hand_made_equals_legacy": round(float((side["hand-made"] == side["legacy"]).mean()), 4)}
print(json.dumps(out, indent=1))
