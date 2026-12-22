import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, numpy as np
import bench0841 as b
from dev.student.unroll import build_unroll
from dev.student.unroll import thin_surface, build_charts, surface_volume, UnrollConfig
from ink3d.volume import Volume
class A: pass
a = A(); a.surface = "m7"; a.teachers = "readerv3"; a.weights_dir = str(Path.home() / "runs/weights"); a.unroll_cfg = ""
dev = torch.device("cuda")
u = build_unroll(a, dev)
P = b.segment_points("20260220213127-w00", Path.home() / "runs/cache0841")
c = P["zyx"][len(P["zyx"]) // 2].astype(int) - 128
vol = Volume(b.VOL9_URL, 0)
def sync(): torch.cuda.synchronize(); return time.time()
t = sync(); ct = torch.from_numpy(vol.read(*c, 256, 256, 256)).to(dev).float(); tr = sync() - t
t = sync(); prob = u.surface_model(ct); tm = sync() - t
for mcp, mode in ((400, "boundary"), (1000, "boundary")):
    cfg = UnrollConfig(min_chart_points=mcp, surface_mode=mode)
    t = sync(); pts, n = thin_surface(prob, cfg, None); tt = sync() - t
    t = sync(); ch = build_charts(pts, n, ct.shape, cfg); tc = sync() - t
    t = sync()
    for x in ch:
        u.teachers[0](surface_volume(ct, x, 17, 8))
    trd = sync() - t
    print(json.dumps({"mcp": mcp, "read": round(tr, 2), "m7": round(tm, 2), "cand": int((prob > 0.5).sum()), "pts": len(pts), "thin": round(tt, 2),
                      "charts": len(ch), "charts_s": round(tc, 2), "reader_s": round(trd, 2), "areas": sorted([int(x.valid.sum()) for x in ch])[-8:]}))
