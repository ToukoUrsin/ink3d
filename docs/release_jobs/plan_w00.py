"""Single-block queue for the w00 infer.py run: the 1024 blocks infer.py makes for the bbox (same rule as infer.main),
each with the number of crops it will compute (seamless, --near-points radius 10), largest first (LPT), blocks with no
crop dropped (a full run writes nothing there either). Usage: plan_w00.py Z0 Y0 X0 Z1 Y1 X1 PTS.npz OUT_QUEUE.txt"""
import itertools, json, sys
import numpy as np
sys.path.insert(0, "/opt/ink3d")
from ink3d.infer import crop_starts, crops_near_points
z0, y0, x0, z1, y1, x1 = map(int, sys.argv[1:7])
allowed = crops_near_points(np.load(sys.argv[7])["zyx"], 256, 128, 10.0)
B = 1024
blocks = [(bz, by, bx, min(bz + B, z1), min(by + B, y1), min(bx + B, x1))
          for bz in range(z0 - z0 % 128, z1, B) for by in range(y0 - y0 % 128, y1, B) for bx in range(x0 - x0 % 128, x1, B)]
rows = []
for b in blocks:
    st = [crop_starts(lo, hi, 256, 128, True) for lo, hi in ((b[0], b[3]), (b[1], b[4]), (b[2], b[5]))]
    n = sum(1 for c in itertools.product(*st) if c in allowed)
    rows.append((n, b))
rows.sort(key=lambda r: -r[0])
q = [r for r in rows if r[0] > 0]
open(sys.argv[8], "w").write("".join(" ".join(map(str, b)) + "\n" for n, b in q))
print(json.dumps({"blocks": len(blocks), "queued": len(q), "crops": sum(n for n, _ in q), "per_block": [n for n, _ in q]}))
