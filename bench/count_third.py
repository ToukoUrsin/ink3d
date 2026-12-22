"""How many 256^3 crops (stride 128) with >= 2% papyrus does one third of a scroll have? Counts on a coarse pyramid level
(no model, CPU only), so whole-third inference cost = crops / (crops per GPU-hour). This is about the number of crops
infer.py computes in its default mode; --seamless computes more (x1.95 at --block 1024, x2.4 at 768; see ink3d/infer.py).
  python bench/count_third.py VOLUME_URL --third 0|1|2 [--level 3]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d.volume import Volume

ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("--third", type=int, default=1); ap.add_argument("--level", type=int, default=3)
ap.add_argument("--crop", type=int, default=256); ap.add_argument("--step", type=int, default=128); ap.add_argument("--min-fill", type=float, default=0.02)
a = ap.parse_args()
f = 1 << a.level; v0 = Volume(a.url, 0); D0 = v0.shape[0]; v = Volume(a.url, a.level); D, H, W = v.shape
z0, z1 = a.third * D0 // 3, (a.third + 1) * D0 // 3
c, s = a.crop // f, a.step // f
n = tot = 0
for z in range(z0 // f, z1 // f, s):
    slab = v.read(z, 0, 0, c, H, W) > 0
    for y in range(0, H - c + s, s):
        for x in range(0, W - c + s, s):
            tot += 1
            if slab[:, y:y + c, x:x + c].mean() >= a.min_fill:
                n += 1
print(json.dumps({"url": a.url, "third": a.third, "z": [z0, z1], "crops_with_papyrus": n, "grid_positions": tot, "level": a.level}))
