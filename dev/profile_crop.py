import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch, numpy as np
from dev.student.unroll import build_unroll
from dev.student.unroll import thin_surface, build_charts, surface_volume, UnrollConfig
from ink3d.volume import Volume
from bench0841 import VOL9_URL
class A: pass
a = A(); a.surface = "m7"; a.teachers = sys.argv[1] if len(sys.argv) > 1 else "readerv3"; a.weights_dir = "weights"; a.unroll_cfg = ""
dev = torch.device("cuda")
u = build_unroll(a, dev)
vol = Volume(VOL9_URL, 0)
T = {}
def tic(k, t0):
    torch.cuda.synchronize(); T[k] = T.get(k, 0) + time.time() - t0; return time.time()
for (z0, y0, x0) in [(6900, 2500, 2500), (6900, 2700, 2700)]:
    t = time.time()
    ct = torch.from_numpy(vol.read(z0, y0, x0, 256, 256, 256)).to(dev).float(); t = tic("read", t)
    prob = u.surface_model(ct); t = tic("m7", t)
    pts, n = thin_surface(prob, u.cfg, None); t = tic("thin", t)
    charts = build_charts(pts, n, ct.shape, u.cfg); t = tic("charts", t)
    sizes = [tuple(c.h.shape) for c in charts]
    for c in charts:
        sv = surface_volume(ct, c, u.teachers[0].layers, u.teachers[0].center); t = tic("sample", t)
        for te in u.teachers:
            te(sv); t = tic("reader", t)
    print(json.dumps({"crop": [z0, y0, x0], "cand": int((prob > u.cfg.surface_threshold).sum()), "pts": int(len(pts)), "charts": len(charts), "sizes": sizes[:12]}))
print(json.dumps({k: round(v, 2) for k, v in T.items()}))
